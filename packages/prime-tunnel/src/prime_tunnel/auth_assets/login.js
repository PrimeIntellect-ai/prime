// Sign-in page for protected tunnels: open the Prime approval page and poll until approved.
(function () {
  var go = document.getElementById("go");
  var status = document.getElementById("status");
  var popup = null;

  function show(html, cls) {
    status.className = "status show" + (cls ? " " + cls : "");
    status.innerHTML = html;
  }
  function esc(s) {
    var d = document.createElement("div");
    d.textContent = s;
    return d.innerHTML;
  }
  function closePopup() {
    try { if (popup) popup.close(); } catch (e) {}
  }

  go.addEventListener("click", function (e) {
    popup = window.open(go.href, "prime-auth", "width=520,height=720");
    if (popup) { e.preventDefault(); popup.focus(); }
    go.textContent = "Reopen sign-in window";
    go.className = "btn secondary";
    show('<span class="spinner"></span>' +
         "<span>Waiting for you to approve in the Prime Intellect window…</span>");
  });

  function poll() {
    fetch(go.dataset.poll, { credentials: "same-origin", cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.status === "done") {
          closePopup();
          show('<span class="spinner"></span><span>Signed in. Redirecting…</span>');
          window.location.replace(d.next || "/");
        } else if (d.status === "denied") {
          closePopup();
          show("<span>Signed in as <b>" + esc(d.user) + "</b>, which doesn’t have access " +
               'to this tunnel. <a href="">Try another account</a></span>', "error");
        } else if (d.status === "expired") {
          show('<span>This sign-in request expired. <a href="">Start again</a></span>', "error");
        } else {
          setTimeout(poll, 2000);
        }
      })
      .catch(function () { setTimeout(poll, 4000); });
  }
  poll();
})();
