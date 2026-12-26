// Set the saved preference before first paint. Storage can be disabled in private windows.
try {
  if (localStorage.getItem("banking77-theme") === "light") {
    document.documentElement.dataset.theme = "light";
  }
} catch {
  /* The default dark palette works without storage. */
}
