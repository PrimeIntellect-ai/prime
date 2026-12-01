"""The Verifiers taskset `prime-hub-taskset`: a stored taskset release, run as an eval.

Verifiers finds a taskset by importing the module its id names, so this module is
what `[env.taskset] id = "prime-hub-taskset"` loads. It needs `prime-hub[verifiers]`.
"""

from prime_hub.loader import HubTaskset, HubTasksetEnv

__all__ = ["HubTaskset", "HubTasksetEnv"]
