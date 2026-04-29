const titleEl = document.getElementById("into-title");
const subtitleEl = document.getElementById("into-subtitle");
const heading = "Hi there, I'm FloatChat";

function typeHeading(text, index = 0) {
  if (!titleEl) return;

  if (index <= text.length) {
    titleEl.textContent = text.slice(0, index);
    const nextDelay = index < text.length ? 85 : 0;
    window.setTimeout(() => typeHeading(text, index + 1), nextDelay);
    return;
  }

  titleEl.classList.add("typed");
  subtitleEl?.classList.add("visible");

  window.setTimeout(() => {
    window.location.href = "chat.html";
  }, 2000);
}

window.addEventListener("DOMContentLoaded", () => {
  typeHeading(heading);
});
