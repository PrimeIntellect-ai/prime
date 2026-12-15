import importlib
import json
import re
import sys
from copy import deepcopy
from importlib import metadata
from typing import Any, get_args, get_type_hints


def defer_environments(orch):
    saved = {}
    train = orch.get("train")
    if isinstance(train, dict) and "source" in train:
        saved["train_source"] = train.pop("source")
    if "eval" in orch:
        saved["eval"] = orch.pop("eval")
    return saved


def model_class(annotation, attribute):
    """The class in an `X | None` field annotation that defines `attribute`."""
    return next(
        (cls for cls in get_args(annotation) or (annotation,) if hasattr(cls, attribute)),
        None,
    )


def component_class(model, builder):
    """The component config class that `model.<builder>()` returns, on prime-rl builds that
    build their components from the entrypoint config."""
    method = getattr(model, builder, None)
    if method is None:
        return None
    return model_class(get_type_hints(method).get("return"), "model_fields")


def resolved_inference_section(config):
    """The resolved `[inference]` section: `config.resolved_inference()` after prime-rl#4928,
    else `config.inference`."""
    resolver = getattr(config, "resolved_inference", None)
    if resolver is not None:
        return resolver()
    return config.inference


def dump_resolved(section, serialization):
    if hasattr(serialization, "dump_resolved_config"):
        return serialization.dump_resolved_config(section)
    return section.model_dump(mode="json")


def is_disaggregated_inference(config):
    inference = getattr(config, "inference", None)
    return getattr(getattr(inference, "deployment", None), "type", None) == "disaggregated"


def legacy_inference(config):
    """The inference component of pre-v0.12 builds, served with `--router None`."""
    section = resolved_inference_section(config)
    inference = section.model_dump(
        mode="json", exclude={"deployment", "slurm", "output_dir", "dry_run"}
    )
    if config.deployment.type == "multi_node":
        inference["router"] = None
    return inference


def disaggregated_components(config, serialization, built=None):
    """The `inference`, `prefill`, and `decode` components of a disaggregated P/D RL run."""
    if built is not None and "engine-prefill" in built and "engine-decode" in built:
        return {
            "inference": dump_resolved(resolved_inference_section(config), serialization),
            "prefill": built["engine-prefill"],
            "decode": built["engine-decode"],
        }
    if hasattr(serialization, "dump_pd_components"):
        section = resolved_inference_section(config)
        pd = serialization.dump_pd_components(section)
        if "prefill" in pd and "decode" in pd:
            return {
                "inference": dump_resolved(section, serialization),
                "prefill": pd["prefill"],
                "decode": pd["decode"],
            }
    raise ValueError(
        "This prime-rl build cannot serialize disaggregated prefill/decode engine configs: "
        "pick a newer image with --image-tag."
    )


def inherit_group_defaults(model, orch, saved):
    """Fill deferred sources with their group's defaults, as prime-rl's validation does."""
    from pydantic import TypeAdapter

    jsonable = TypeAdapter(Any).dump_python
    groups = getattr(model.model_fields["orchestrator"].annotation, "model_fields", {})
    for name, key in (("train", "train_source"), ("eval", "eval")):
        if key not in saved or name not in groups:
            continue
        group = model_class(groups[name].annotation, "inherit_group_defaults")
        if group is None:
            continue
        hook = group.inherit_group_defaults
        if name == "train":
            block = hook({**deepcopy(orch.get("train") or {}), "source": saved[key]})
            saved[key] = jsonable(block["source"], mode="json")
        else:
            saved[key] = jsonable(hook(deepcopy(saved[key])), mode="json")


def restore_environments(orch, saved):
    if "train_source" in saved:
        orch.setdefault("train", {})["source"] = saved["train_source"]
    if "eval" in saved:
        orch["eval"] = saved["eval"]


def check_deferred_settings(model, data, deferred, mode):
    """Validate deferred blocks without their environment sources, which need plugins."""
    probe = deepcopy(data)
    blocks = {"orchestrator.eval": deferred["eval"]} if "eval" in deferred else {}
    if mode != "rl":
        blocks = dict(deferred)
    for path, block in blocks.items():
        *parents, name = path.split(".")
        target = probe
        for parent in parents:
            target = target.setdefault(parent, {})
        target[name] = (
            {key: value for key, value in block.items() if key != "source"}
            if isinstance(block, dict)
            else block
        )
    if not blocks:
        return
    from pydantic import ValidationError

    try:
        model.model_validate(probe)
        return
    except ValidationError as exc:
        errors = exc.errors(include_input=False)
    except Exception:
        return
    prefixes = [tuple(path.split(".")) for path in blocks]
    problems = [
        error
        for error in errors
        if any(
            deferred_block_error(tuple(error["loc"]), error["type"], prefix) for prefix in prefixes
        )
    ]
    if problems:
        raise ValueError(format_errors(problems))


def deferred_block_error(loc, kind, block):
    if loc[: len(block)] != block:
        return False
    if len(loc) == len(block):
        # Validators on the block itself can need the removed sources; its type cannot.
        return kind not in ("value_error", "assertion_error")
    return loc[len(block)] != "source"


def format_errors(errors):
    return "Config validation failed:\n" + "\n".join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in errors
    )


def reject_unsupported_hosted_settings(config):
    if config.clean:
        raise ValueError("clean = true is unsupported for hosted runs: start a new run instead.")
    deployment = config.deployment
    if is_disaggregated_inference(config):
        if deployment.type != "multi_node":
            raise ValueError(
                'Disaggregated inference (inference.deployment.type = "disaggregated") '
                'requires deployment.type = "multi_node" for hosted runs.'
            )
        if getattr(deployment, "num_infer_replicas", 1) != 1:
            raise ValueError(
                "Disaggregated hosted RL runs support a single inference replica "
                "(deployment.num_infer_replicas = 1): scale prefill and decode via "
                "inference.deployment.num_prefill_replicas and num_decode_replicas."
            )
        if not getattr(deployment, "num_infer_nodes", None):
            raise ValueError(
                "Disaggregated hosted RL runs need inference nodes: set "
                "deployment.num_infer_nodes to match the prefill and decode node count."
            )
        router = getattr(config.inference, "router", None)
        if getattr(router, "type", None) == "llm-d":
            raise ValueError(
                'inference.router.type = "llm-d" is unsupported with disaggregated inference '
                'for hosted runs: use type = "vllm-router".'
            )
    if config.inference is not None:
        offloads = [getattr(config.inference, "kv_cache_offload", None)]
        infer_dep = getattr(config.inference, "deployment", None)
        offloads.extend(
            getattr(infer_dep, attr, None)
            for attr in ("prefill_kv_cache_offload", "decode_kv_cache_offload")
        )
        if any(getattr(offload, "type", None) == "mooncake" for offload in offloads):
            raise ValueError(
                'Mooncake KV cache offload (type = "mooncake") is unsupported for hosted runs.'
            )
    # Hosted runs start the orchestrator only alongside their own inference pods, so a
    # single-node run without inference GPUs is trainer-only, as multi-node runs with
    # num_infer_nodes = 0 are in prime-rl.
    trainer_only = deployment.type == "single_node" and (
        config.inference is None or deployment.num_infer_gpus == 0
    )
    if trainer_only and getattr(getattr(config.trainer, "data", None), "fake", None) is None:
        raise ValueError(
            "Hosted RL runs need inference GPUs: set deployment.num_infer_gpus and an "
            "[inference] table, or use fake trainer data (trainer.data.fake) for a "
            "trainer-only run."
        )


def supervised_online_eval(model, data, serialization):
    """Trainer, eval process, inference and optional router components for a
    supervised run's online evals, split as prime-rl's launcher does.

    The eval sources need environment plugins, so they are lifted out while
    the rest validates: prime-rl's own online-eval setup (inference sizing,
    weight broadcast, model wiring) still runs, and the sources come back
    with their group defaults for the hosted eval process to load.
    """
    from pydantic import TypeAdapter, create_model, model_validator

    sources = data["eval"].get("source")
    if not isinstance(sources, list) or not sources:
        raise ValueError(
            "At least one eval source is required. Add an [[eval.source]] block, "
            "or drop the [eval] block to train without online evals."
        )
    if data.get("inference") is None:
        raise ValueError(
            "Hosted online evals need an [inference] table: the eval scores the "
            "weights the trainer broadcasts to the run's own inference."
        )
    if "eval" not in model.model_fields:
        raise ValueError(
            "This prime-rl build has no online evals for this mode: pick a newer image "
            "with --image-tag, or drop the [eval] block."
        )
    evaluation = model_class(model.model_fields["eval"].annotation, "model_fields")

    class EvalWithoutSources(evaluation):
        @model_validator(mode="after")
        def validate_non_empty_sources(self):
            return self

    validators = {}
    if hasattr(model, "components"):
        # prime-rl builds every component while it validates, and the online evals need their
        # sources: the cluster's launch builds them.
        validators["validate_components"] = model_validator(mode="after")(lambda self: self)
    hosted = create_model(
        f"Hosted{model.__name__}",
        __base__=model,
        __validators__=validators,
        eval=(EvalWithoutSources | None, None),
    )
    config = hosted.model_validate({**data, "eval": {**data["eval"], "source": []}})
    group = model_class(model.model_fields["eval"].annotation, "inherit_group_defaults")
    if group is not None:
        sources = group.inherit_group_defaults({**data["eval"], "source": sources})["source"]
    sources = TypeAdapter(Any).dump_python(sources, mode="json")
    reject_unsupported_online_eval_settings(config)

    multi = config.deployment.type == "multi_node"
    trainer = config.model_dump(
        mode="json",
        exclude={"inference"} | ({"deployment", "slurm", "dry_run", "clean"} if multi else set()),
    )
    trainer_class = component_class(model, "trainer_config")
    if trainer_class is not None:
        trainer = {
            key: value for key, value in trainer.items() if key in trainer_class.model_fields
        }
    if hasattr(config, "weight_broadcast_config"):
        trainer["weight_broadcast"] = config.weight_broadcast_config(
            "0.0.0.0" if multi else "localhost"
        )
    # The trainer schedules its weight broadcasts from the eval sources.
    trainer["eval"]["source"] = sources
    evals = config.eval.model_dump(mode="json")
    eval_wb = (
        config.weight_broadcast_config()
        if hasattr(config, "weight_broadcast_config")
        else (config.weight_broadcast and config.weight_broadcast.model_dump(mode="json"))
    )
    evals.update(
        source=sources,
        model=config.model.name,
        max_steps=config.max_steps,
        log={"level": config.log.level, "json_logging": config.log.json_logging},
        weight_broadcast=eval_wb,
    )
    eval_component = component_class(model, "online_eval_config") or type(config.eval)
    if "monitors" in eval_component.model_fields:
        evals["monitors"] = eval_monitors(config, eval_component)
    if "resume" in eval_component.model_fields:
        evals["resume"] = config.resume.model_dump(mode="json") if config.resume else None
    if "ckpt_output_dir" in eval_component.model_fields:
        ckpt = getattr(config, "ckpt", None)
        ckpt_dir = getattr(ckpt, "output_dir", None) if ckpt is not None else None
        evals["ckpt_output_dir"] = str(ckpt_dir or config.run_dir)
    if (
        not multi
        and isinstance(evals.get("client"), dict)
        and evals["client"].get("admin_base_url") is None
        and getattr(config.inference, "router", None) is not None
        and getattr(config.inference, "backend_port", None) is not None
    ):
        host = config.inference.server.host or "localhost"
        evals["client"]["admin_base_url"] = [f"http://{host}:{config.inference.backend_port}/v1"]

    components = {"trainer": trainer, "orchestrator": evals}
    if hasattr(serialization, "dump_components") and hasattr(config, "engine_configs"):
        engines = config.engine_configs()
        if "engine" in engines:
            components["inference"] = engines["engine"].model_dump(mode="json")
        else:
            components["inference"] = legacy_inference(config)
        router = config.router_config() if hasattr(config, "router_config") else None
        if router is not None:
            components["router"] = router.model_dump(mode="json")
    else:
        components["inference"] = legacy_inference(config)
    return config, components


def reject_unsupported_online_eval_settings(config):
    if config.clean:
        raise ValueError("clean = true is unsupported for hosted runs: start a new run instead.")
    inference_deployment = getattr(config.inference, "deployment", None)
    if getattr(inference_deployment, "type", None) == "disaggregated":
        raise ValueError(
            'inference.deployment type = "disaggregated" is unsupported for hosted runs.'
        )
    deployment = config.deployment
    if deployment.type == "multi_node":
        missing = not getattr(deployment, "num_infer_nodes", None)
    else:
        missing = not getattr(deployment, "num_infer_gpus", None)
    if missing:
        raise ValueError(
            "Hosted online evals need inference GPUs: set deployment.num_infer_gpus "
            "(or num_infer_nodes for multi-node runs)."
        )


def eval_monitors(config, evaluation):
    """The eval process reports to the trainer's monitors. Schemas before the
    shared monitors config give it its own, whose platform monitor only names
    the run."""
    monitors = model_class(evaluation.model_fields["monitors"].annotation, "model_fields")
    if monitors is not None and isinstance(config.monitors, monitors):
        return config.monitors.model_dump(mode="json")
    prime = config.monitors.prime
    return {
        "wandb": config.monitors.wandb and config.monitors.wandb.model_dump(mode="json"),
        "file": config.monitors.file and config.monitors.file.model_dump(mode="json"),
        "prime": prime and {"name": prime.name},
    }


def component_serialization():
    """The prime-rl module that dumps component configs: configs.base, or utils.config before it."""
    for module in ("prime_rl.configs.base", "prime_rl.utils.config"):
        try:
            serialization = importlib.import_module(module)
        except ModuleNotFoundError as error:
            if not module.startswith(error.name or "-"):
                raise
            continue
        if hasattr(serialization, "dump_components"):
            return serialization
    return serialization


def trainer_component(config, serialization):
    """The trainer's config: built by prime-rl when it builds components, else the whole config."""
    if hasattr(serialization, "dump_components"):
        return serialization.dump_components(config)["trainer"]
    return config.model_dump(mode="json")


def installed_commit(install):
    if "vcs_info" in install:
        return install["vcs_info"].get("commit_id")
    archive = re.fullmatch(
        r"https://github\.com/PrimeIntellect-ai/prime-rl/archive/([0-9a-f]{40})\.tar\.gz",
        install.get("url", ""),
    )
    if archive and install.get("subdirectory") == "packages/prime-rl-configs":
        return archive.group(1)
    return None


def config_class(mode):
    """The entrypoint config of `mode`, after or before prime-rl moved it to configs.entrypoints."""
    name = {"rl": "RLConfig", "sft": "SFTConfig", "pretrain": "PretrainConfig"}[mode]
    for module in (f"prime_rl.configs.entrypoints.{mode}", f"prime_rl.configs.{mode}"):
        try:
            return getattr(importlib.import_module(module), name)
        except ModuleNotFoundError as error:
            if not module.startswith(error.name or "-"):
                raise
    if mode == "pretrain":
        raise ValueError(
            "This prime-rl build has no pretrain mode: pick a newer image with --image-tag."
        )
    raise ValueError(f"This prime-rl build has no {mode} config.")


def normalize(request):
    data = deepcopy(request["config"])
    if data.pop("k8s", None):
        raise ValueError(
            "[k8s] is not supported for hosted runs: Platform manages deployment settings. "
            "Remove the [k8s] table."
        )
    serialization = component_serialization()

    mode = request["mode"]
    model = config_class(mode)
    # Schema launchers normally provide SLURM settings.
    if (data.get("deployment") or {}).get("type") == "multi_node" and "slurm" not in data:
        data["slurm"] = {}
    # Platforms that run supervised online evals take them as components;
    # older ones validate the deferred blocks themselves.
    components_supported = mode != "rl" and request.get("online_eval_components")
    if components_supported and isinstance(data.get("eval"), dict):
        config, components = supervised_online_eval(model, data, serialization)
    elif components_supported:
        stray = [key for key in ("inference", "weight_broadcast") if data.get(key) is not None]
        if stray:
            raise ValueError(
                f"{' and '.join(f'[{key}]' for key in stray)} only "
                f"{'apply' if len(stray) > 1 else 'applies'} to online evals: add an "
                f"[eval] block, or remove {'them' if len(stray) > 1 else 'it'}."
            )
        config = model.model_validate(data)
        components = {"trainer": trainer_component(config, serialization)}
    elif mode != "rl":
        deferred = {key: data.pop(key) for key in request["sft_online_eval_keys"] if key in data}
        config = model.model_validate(data)
        check_deferred_settings(model, data, deferred, mode)
        components = {"trainer": trainer_component(config, serialization) | deferred}
    else:
        deferred = defer_environments(data.get("orchestrator") or {})
        config = model.model_validate(data)
        reject_unsupported_hosted_settings(config)
        check_deferred_settings(model, data, deferred, mode)
        disaggregated = is_disaggregated_inference(config)
        if hasattr(serialization, "dump_components"):
            built = serialization.dump_components(config)
            components = {
                key: built[key] for key in ("trainer", "orchestrator", "router") if key in built
            }
            if disaggregated:
                components.update(disaggregated_components(config, serialization, built))
            elif "engine" in built:
                components["inference"] = built["engine"]
            elif config.inference is not None:
                components["inference"] = legacy_inference(config)
        elif hasattr(serialization, "dump_rl_components"):
            components = serialization.dump_rl_components(config)
            if disaggregated:
                components.update(disaggregated_components(config, serialization))
        else:
            components = {
                "trainer": config.trainer.model_dump(mode="json"),
                "orchestrator": config.orchestrator.model_dump(mode="json"),
            }
            if disaggregated:
                components.update(disaggregated_components(config, serialization))
            elif config.inference is not None:
                components["inference"] = legacy_inference(config)
        inherit_group_defaults(model, data.get("orchestrator") or {}, deferred)
        if "orchestrator" in components:
            restore_environments(components["orchestrator"], deferred)
    return {
        "contract_version": 4,
        "mode": mode,
        "schema_commit": request["schema_commit"],
        "deployment": config.deployment.model_dump(mode="json"),
        "components": components,
    }


def main():
    try:
        request = json.load(sys.stdin)
        dist = metadata.distribution("prime-rl-configs")
        install = json.loads(dist.read_text("direct_url.json") or "{}")
        actual = installed_commit(install)
        expected = request["schema_commit"]
        if actual != expected:
            raise ValueError(f"schema provenance mismatch: expected {expected}, installed {actual}")
        result = {"artifact": normalize(request)}
        print(json.dumps(result, allow_nan=False))
    except Exception as exc:
        from pydantic import ValidationError

        if isinstance(exc, ValidationError):
            error = format_errors(exc.errors(include_input=False))
        else:
            error = str(exc)
        print(json.dumps({"error": error}))
        sys.exit(1)


if __name__ == "__main__":
    main()
