
// Check SMS Message
async function checkMessage() {

    const message = document.getElementById("message").value;
    const result = document.getElementById("result");
    const button = document.getElementById("checkBtn");

    // Check empty message
    if (!message.trim()) {
        showResult("error", "Please enter a message!");
        return;
    }

    // Loading state
    button.disabled = true;
    button.innerHTML = "⏳ Analyzing Message...";
    result.style.display = "none";

    try {

        // Send message to Flask backend
        const response = await fetch("/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })
        });

        const data = await response.json();

        // Check response
        if (!response.ok) {
            throw new Error(data.error || "Something went wrong");
        }

        // Display prediction result
        if (data.prediction === "SPAM") {

            showResult(
                "spam",
                "⚠️ SPAM MESSAGE DETECTED",
                data.confidence
            );

        } else {

            showResult(
                "ham",
                "✓ SAFE (HAM) MESSAGE",
                data.confidence
            );

        }

    } catch (error) {

        showResult("error", error.message);

    } finally {

        // Reset button
        button.disabled = false;
        button.innerHTML = "Check Message";

    }
}


// Display result with confidence progress bar
function showResult(type, message, confidence) {

    const result = document.getElementById("result");

    result.style.display = "block";
    result.className = "result " + type;

    // Clear previous result
    result.replaceChildren();

    // Display prediction message
    const heading = document.createElement("div");
    heading.textContent = message;

    result.appendChild(heading);

    // Display confidence score
    if (type !== "error" && confidence !== undefined) {

        const score = Number(confidence);

        if (Number.isFinite(score)) {

            const safeScore = Math.min(100, Math.max(0, score));

            // Confidence label
            const label = document.createElement("p");
            label.className = "confidence-label";
            label.textContent = `Confidence: ${safeScore}%`;

            // Progress bar background
            const bar = document.createElement("div");
            bar.className = "confidence-bar";

            // Progress bar fill
            const fill = document.createElement("div");
            fill.className = "confidence-fill";
            fill.style.width = "0%";

            bar.appendChild(fill);

            result.appendChild(label);
            result.appendChild(bar);

            // Animate progress bar
            requestAnimationFrame(() => {
                fill.style.width = safeScore + "%";
            });
        }
    }
}


// Clear message
function clearMessage() {

    document.getElementById("message").value = "";

    const result = document.getElementById("result");

    result.style.display = "none";
    result.replaceChildren();

}

function loadSample(type) {

    const messageBox = document.getElementById("message");

    if (type === "spam") {
        messageBox.value =
            "Congratulations! You have won a free prize. Claim now!";
    } else {
        messageBox.value =
            "Hey, are we still meeting for lunch today?";
    }

    document.getElementById("result").style.display = "none";
}
