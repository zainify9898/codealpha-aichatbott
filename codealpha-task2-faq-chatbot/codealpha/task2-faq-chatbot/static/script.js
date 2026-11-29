const chatBox = document.getElementById("chat-box");
const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");

function addMessage(text, who) {
  const div = document.createElement("div");
  div.className = "message " + (who === "user" ? "user-message" : "bot-message");
  div.textContent = text;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

async function sendMessage(text) {
  addMessage(text, "user");
  const typing = addMessage("Typing...", "bot");
  typing.classList.add("typing");
  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();
    typing.remove();
    addMessage(data.answer || "Sorry, something went wrong.", "bot");
  } catch (err) {
    typing.remove();
    addMessage("Sorry, I could not reach the server. Please try again.", "bot");
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = userInput.value.trim();
  if (!text) return;
  userInput.value = "";
  sendMessage(text);
});

document.querySelectorAll(".example-btn").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.textContent.trim()));
});
