// Aether Engine v1.0 Documentation Site — Zero-Dependency Client Script
// Features: live search filtering, scroll-spy active section highlight,
// one-click code-block copy buttons with "Copied!" toast, mobile sidebar toggle,
// and crate category filter pills.

(function () {
  "use strict";

  const body = document.body;
  const searchInput = document.getElementById("doc-search");
  const searchWrap = document.querySelector(".search-wrap");
  const searchClear = document.getElementById("search-clear");
  const searchStatus = document.getElementById("search-status");
  const emptyBanner = document.getElementById("empty-search");
  const sidebar = document.getElementById("sidebar");
  const menuToggle = document.getElementById("menu-toggle");
  const backdrop = document.getElementById("sidebar-backdrop");
  const navLinks = Array.from(document.querySelectorAll(".sidebar-nav a"));
  const sections = Array.from(document.querySelectorAll("section[data-searchable]"));
  const toastEl = ensureToast();

  let toastTimer = null;

  function ensureToast() {
    let el = document.getElementById("copy-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "copy-toast";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      document.body.appendChild(el);
    }
    return el;
  }

  function showToast(message) {
    toastEl.textContent = message;
    toastEl.classList.add("show");
    if (toastTimer) {
      window.clearTimeout(toastTimer);
    }
    toastTimer = window.setTimeout(function () {
      toastEl.classList.remove("show");
    }, 1800);
  }

  // ---------- Copy Buttons for Code Blocks ----------
  function fallbackCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    area.style.pointerEvents = "none";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_err) {
      ok = false;
    }
    document.body.removeChild(area);
    return ok;
  }

  function copyText(text, btn) {
    const finish = function (ok) {
      if (ok) {
        btn.classList.add("copied");
        const prev = btn.dataset.label || "Copy";
        btn.textContent = "Copied!";
        showToast("Copied!");
        window.setTimeout(function () {
          btn.classList.remove("copied");
          btn.textContent = prev;
        }, 1600);
      } else {
        showToast("Select text and press Ctrl+C");
      }
    };

    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        function () {
          finish(true);
        },
        function () {
          finish(fallbackCopy(text));
        }
      );
    } else {
      finish(fallbackCopy(text));
    }
  }

  function initCopyButtons() {
    const blocks = Array.from(document.querySelectorAll("pre"));
    blocks.forEach(function (pre) {
      let wrapper = pre.closest(".code-block");
      let header = wrapper ? wrapper.querySelector(".code-header") : null;
      if (!wrapper) {
        wrapper = document.createElement("div");
        wrapper.className = "code-block";
        pre.parentNode.insertBefore(wrapper, pre);
        wrapper.appendChild(pre);
      }
      if (!header) {
        header = document.createElement("div");
        header.className = "code-header";
        const label = document.createElement("span");
        label.textContent = pre.dataset.lang || "shell";
        header.appendChild(label);
        wrapper.insertBefore(header, pre);
      }
      if (!header.querySelector(".copy-btn")) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "copy-btn";
        btn.dataset.label = "Copy";
        btn.textContent = "Copy";
        btn.setAttribute("aria-label", "Copy code snippet");
        btn.addEventListener("click", function () {
          const code = pre.querySelector("code");
          const raw = code ? code.innerText : pre.innerText;
          copyText(raw.replace(/\n$/, ""), btn);
        });
        header.appendChild(btn);
      }
    });
  }

  // ---------- Mobile Sidebar Toggle ----------
  function closeSidebar() {
    body.classList.remove("sidebar-open");
    if (menuToggle) {
      menuToggle.setAttribute("aria-expanded", "false");
    }
  }

  function initSidebarToggle() {
    if (!menuToggle) return;
    menuToggle.addEventListener("click", function () {
      const open = body.classList.toggle("sidebar-open");
      menuToggle.setAttribute("aria-expanded", String(open));
    });
    if (backdrop) {
      backdrop.addEventListener("click", closeSidebar);
    }
    navLinks.forEach(function (link) {
      link.addEventListener("click", function () {
        if (window.innerWidth <= 960) {
          closeSidebar();
        }
      });
    });
    window.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && body.classList.contains("sidebar-open")) {
        closeSidebar();
      }
    });
  }

  // ---------- Scroll-Spy Active Section Highlight ----------
  function initScrollSpy() {
    const hashLinks = navLinks.filter(function (a) {
      const href = a.getAttribute("href") || "";
      return href.startsWith("#") && href.length > 1;
    });
    if (hashLinks.length === 0) return;

    const targetMap = new Map();
    hashLinks.forEach(function (link) {
      const id = link.getAttribute("href").slice(1);
      const target = document.getElementById(id);
      if (target) targetMap.set(id, { link: link, target: target });
    });

    function setActive(id) {
      hashLinks.forEach(function (l) {
        l.classList.remove("active");
      });
      const entry = targetMap.get(id);
      if (entry) {
        entry.link.classList.add("active");
      }
    }

    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(
        function (entries) {
          const visible = entries
            .filter(function (e) {
              return e.isIntersecting;
            })
            .sort(function (a, b) {
              return a.boundingClientRect.top - b.boundingClientRect.top;
            });
          if (visible.length > 0) {
            setActive(visible[0].target.id);
          }
        },
        {
          rootMargin: "-82px 0px -65% 0px",
          threshold: [0.01, 0.25],
        }
      );
      targetMap.forEach(function (entry) {
        observer.observe(entry.target);
      });
    } else {
      window.addEventListener(
        "scroll",
        function () {
          let current = null;
          targetMap.forEach(function (entry, id) {
            if (entry.target.getBoundingClientRect().top <= 130) {
              current = id;
            }
          });
          if (current) setActive(current);
        },
        { passive: true }
      );
    }

    // Highlight initial hash or top section.
    const initial = window.location.hash ? window.location.hash.slice(1) : "";
    if (initial && targetMap.has(initial)) {
      setActive(initial);
    } else if (hashLinks[0]) {
      hashLinks[0].classList.add("active");
    }
  }

  // ---------- Crate Table Category Filter Pills ----------
  let activeCrateCategory = "all";

  function applyCrateFilters() {
    const query = searchInput ? searchInput.value.trim().toLowerCase() : "";
    const rows = Array.from(document.querySelectorAll("#crates-table tbody tr"));
    rows.forEach(function (row) {
      const cat = (row.dataset.category || "").toLowerCase();
      const text = row.innerText.toLowerCase();
      const catMatch = activeCrateCategory === "all" || cat === activeCrateCategory;
      const queryMatch = !query || text.includes(query);
      row.classList.toggle("hidden-by-filter", !(catMatch && queryMatch));
    });
  }

  function initFilterPills() {
    const pills = Array.from(document.querySelectorAll(".filter-pill[data-crate-filter]"));
    pills.forEach(function (pill) {
      pill.addEventListener("click", function () {
        pills.forEach(function (p) {
          p.classList.remove("active");
        });
        pill.classList.add("active");
        activeCrateCategory = (pill.dataset.crateFilter || "all").toLowerCase();
        applyCrateFilters();
      });
    });
  }

  // ---------- Live Search Filtering ----------
  function applySearch() {
    const raw = searchInput ? searchInput.value : "";
    const query = raw.trim().toLowerCase();

    if (searchWrap) {
      searchWrap.classList.toggle("has-query", query.length > 0);
    }

    let visibleSections = 0;
    sections.forEach(function (sec) {
      if (!query) {
        sec.classList.remove("hidden-by-search");
        visibleSections += 1;
        return;
      }
      const haystack = (
        (sec.dataset.keywords || "") +
        " " +
        sec.innerText
      ).toLowerCase();
      const match = haystack.includes(query);
      sec.classList.toggle("hidden-by-search", !match);
      if (match) visibleSections += 1;
    });

    // Also filter individual rows inside crate & CLI tables if query matches inside section.
    applyCrateFilters();

    // Filter sidebar links and guide items.
    let visibleLinks = 0;
    navLinks.forEach(function (link) {
      if (!query) {
        link.parentElement.classList.remove("hidden-by-search");
        visibleLinks += 1;
        return;
      }
      const href = link.getAttribute("href") || "";
      const text = link.innerText.toLowerCase();
      let match = text.includes(query);
      if (!match && href.startsWith("#")) {
        const target = document.getElementById(href.slice(1));
        if (target && !target.classList.contains("hidden-by-search")) {
          match = true;
        }
      }
      link.parentElement.classList.toggle("hidden-by-search", !match);
      if (match) visibleLinks += 1;
    });

    // Hide empty sidebar groups cleanly while searching.
    if (sidebar) {
      Array.from(sidebar.querySelectorAll(".sidebar-group")).forEach(function (grp) {
        const anyVisible = grp.querySelector("li:not(.hidden-by-search)") !== null;
        grp.classList.toggle("hidden-by-search", !anyVisible && query.length > 0);
      });
    }

    if (searchStatus) {
      if (!query) {
        searchStatus.textContent = "";
      } else {
        searchStatus.textContent =
          visibleSections +
          (visibleSections === 1 ? " section" : " sections") +
          " · " +
          visibleLinks +
          (visibleLinks === 1 ? " link" : " links");
      }
    }

    if (emptyBanner) {
      emptyBanner.classList.toggle("visible", query.length > 0 && visibleSections === 0);
    }
  }

  function initSearch() {
    if (!searchInput) return;
    searchInput.addEventListener("input", applySearch);

    if (searchClear) {
      searchClear.addEventListener("click", function () {
        searchInput.value = "";
        applySearch();
        searchInput.focus();
      });
    }

    window.addEventListener("keydown", function (ev) {
      const target = ev.target;
      const inInput =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable);

      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        searchInput.focus();
        searchInput.select();
      } else if (ev.key === "/" && !inInput) {
        ev.preventDefault();
        searchInput.focus();
      } else if (ev.key === "Escape" && document.activeElement === searchInput) {
        searchInput.value = "";
        applySearch();
        searchInput.blur();
      }
    });
  }

  // ---------- Bootstrap ----------
  initCopyButtons();
  initSidebarToggle();
  initScrollSpy();
  initFilterPills();
  initSearch();
})();
