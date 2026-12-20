/* Preserve old export bookmarks after splitting the flat reference. */
(() => {
  function followExport() {
    let anchor;
    try {
      anchor = decodeURIComponent(window.location.hash.slice(1));
    } catch (_) {
      return;
    }
    const link = document.getElementById(anchor);
    if (link && link.tagName === "A" && link.classList.contains("api-reference-link")) {
      window.location.replace(link.href);
    }
  }
  window.addEventListener("hashchange", followExport);
  if (typeof document$ !== "undefined") {
    document$.subscribe(followExport);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", followExport);
  } else {
    followExport();
  }
})();
