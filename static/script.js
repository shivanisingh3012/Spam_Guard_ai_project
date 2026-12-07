const messageBox = document.getElementById("message");
messageBox.addEventListener("input", () => {
    document.getElementById("charCount").textContent = `${messageBox.value.length} / 5000`;
});

async function checkMessage() {
    const message = messageBox.value;
    const result = document.getElementById("result");
    const button = document.getElementById("checkBtn");
    if (!message.trim()) {
        showError("Add a message first, then run the scan.");
        messageBox.focus();
        return;
    }
    button.disabled = true;
    button.querySelector("span").textContent = "Analyzing message…";
    result.style.display = "none";
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "The scan could not be completed.");
        showResult(data);
    } catch (error) {
        showError(error.message || "Could not reach the scanner. Please try again.");
    } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Analyze message";
    }
}

function showResult(data) {
    const result = document.getElementById("result");
    const spam = data.prediction === "SPAM";
    const review = data.prediction === "REVIEW";
    const spamScore = Math.max(0, Math.min(100, Number(data.spam_probability) || 0));
    result.className = `result ${spam ? "spam" : review ? "review" : "ham"}`;
    result.replaceChildren();
    const top = document.createElement("div");
    top.className = "result-top";
    const icon = document.createElement("span");
    icon.className = "result-icon";
    icon.textContent = spam ? "!" : review ? "?" : "✓";
    const titleWrap = document.createElement("div");
    const title = document.createElement("div");
    title.className = "result-label";
    title.textContent = spam ? "Potential spam detected" : review ? "Needs a closer look" : "No strong spam signals found";
    const subtitle = document.createElement("div");
    subtitle.className = "result-sub";
    subtitle.textContent = review
        ? "This message combines account-related wording with a link. It may be legitimate; open the official app or website directly."
        : spam
            ? "The model found patterns often seen in unwanted or deceptive texts. Review the sender before acting."
            : "This looks less like spam, but the scanner can make mistakes. Verify unexpected requests directly.";
    titleWrap.append(title, subtitle);
    const confidence = document.createElement("div");
    confidence.className = "confidence";
    const scoreLabel = document.createElement("small");
    scoreLabel.textContent = "SPAM SCORE";
    const scoreValue = document.createElement("span");
    scoreValue.textContent = `${spamScore.toFixed(1)}%`;
    confidence.append(scoreLabel, scoreValue);
    top.append(icon, titleWrap, confidence);
    const track = document.createElement("div");
    track.className = "confidence-track";
    const fill = document.createElement("div");
    fill.className = "confidence-fill";
    fill.style.width = `${spamScore}%`;
    track.append(fill);
    const heading = document.createElement("div");
    heading.className = "reasons-title";
    heading.textContent = "WHY THIS RESULT";
    const list = document.createElement("ul");
    list.className = "reasons";
    (data.reasons || []).forEach(reason => {
        const item = document.createElement("li");
        item.textContent = reason;
        list.append(item);
    });
    result.append(top, track, heading, list);
    result.style.display = "block";
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(message) {
    const result = document.getElementById("result");
    result.className = "result error";
    result.textContent = message;
    result.style.display = "block";
}

function clearMessage() {
    messageBox.value = "";
    document.getElementById("charCount").textContent = "0 / 5000";
    const result = document.getElementById("result");
    result.style.display = "none";
    result.replaceChildren();
    messageBox.focus();
}

function loadSample(type) {
    messageBox.value = type === "spam"
        ? "URGENT! Congratulations, you have won a £900 prize. Claim now at http://example.com"
        : "Hey, are we still meeting for lunch today? I can be there around 1.";
    messageBox.dispatchEvent(new Event("input"));
    messageBox.focus();
    document.getElementById("result").style.display = "none";
}
