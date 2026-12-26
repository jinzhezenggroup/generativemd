/*
 * Fix mobile/article-header sidebar toggle in sphinx-book-theme 1.4+ / pydata-sphinx-theme 0.17+.
 *
 * Root cause: sphinx-book-theme hides `#pst-header` (display: none) and renders its own visible
 * `.primary-toggle` and `.secondary-toggle` buttons inside `.bd-header-article`. However, both
 * pydata-sphinx-theme.js and sphinx-book-theme.js call `document.querySelector(".primary-toggle")`
 * / `document.querySelector(".secondary-toggle")`, which binds click handlers ONLY to the first
 * (hidden) button inside `#pst-header`, leaving the visible mobile/article-header toggle buttons
 * unresponsive on phones and narrow viewports.
 *
 * Forwarding clicks from the extra visible toggle buttons to the first bound button restores both
 * mobile modal drawers (< 992px) and desktop sidebar collapse (>= 992px), and automatically turns
 * into a no-op if a future theme release removes the duplicate hidden header button.
 */
(function () {
  function wireDuplicateSidebarToggles() {
    var classes = ["primary-toggle", "secondary-toggle"];
    for (var i = 0; i < classes.length; i++) {
      var buttons = Array.prototype.slice.call(
        document.querySelectorAll("." + classes[i])
      );
      if (buttons.length < 2) continue;
      var boundBtn = buttons[0];
      for (var j = 1; j < buttons.length; j++) {
        (function (visibleBtn, targetBtn) {
          if (visibleBtn.dataset.gmdToggleWired === "1") return;
          visibleBtn.dataset.gmdToggleWired = "1";
          visibleBtn.addEventListener("click", function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            targetBtn.click();
          });
        })(buttons[j], boundBtn);
      }
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wireDuplicateSidebarToggles);
  } else {
    wireDuplicateSidebarToggles();
  }
})();
