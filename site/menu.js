// Top bar: the mobile menu, the line under the bar once you scroll, and the current section.
const btn = document.querySelector(".menu-btn");
const nav = document.getElementById("nav");
if (btn && nav) {
  const set = (open) => {
    nav.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", String(open));
    btn.setAttribute("aria-label", open ? "Close menu" : "Menu");
  };
  btn.addEventListener("click", () => set(!nav.classList.contains("open")));
  nav.addEventListener("click", (e) => { if (e.target.closest("a")) set(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") set(false); });
}
document.querySelectorAll(".year").forEach((el) => { el.textContent = new Date().getFullYear(); });

const links = nav ? [...nav.querySelectorAll('a[href^="#"]')] : [];
const onScroll = () => {
  document.querySelector(".top").classList.toggle("scrolled", scrollY > 8);
  // the section that crosses a line a third of the way down the window, if the bar links to it
  const line = innerHeight / 3;
  for (const link of links) {
    const box = document.querySelector(link.hash).getBoundingClientRect();
    if (box.top <= line && box.bottom > line) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
};
addEventListener("scroll", onScroll, { passive: true });
onScroll();
