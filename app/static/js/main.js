document.addEventListener("DOMContentLoaded", () => {

    const form = document.getElementById("detection-form");
    const overlay = document.getElementById("loading-overlay");
    const button = document.getElementById("detect-button");
    const buttonText = document.getElementById("button-text");
    const message = document.getElementById("loading-message");

    let submitting = false;
    let loadingTimer = null;

    const messages = [
        "Retrieving satellite imagery...",
        "Processing the detection request...",
        "Waiting for the detection results...",
        "Analysis in progress. Please wait..."
    ];

    if (form) {
        form.addEventListener("submit", (event) => {

            if (submitting) {
                event.preventDefault();
                return;
            }

            submitting = true;

            button.disabled = true;
            buttonText.textContent = "Analyzing...";
            overlay.hidden = false;

            form.setAttribute("aria-busy", "true");

            let index = 0;

            loadingTimer = setInterval(() => {
                index = Math.min(
                    index + 1,
                    messages.length - 1
                );

                message.textContent = messages[index];
            }, 2500);

        });
    }

    window.addEventListener("pageshow", () => {

        submitting = false;

        if (loadingTimer) {
            clearInterval(loadingTimer);
        }

        if (overlay) {
            overlay.hidden = true;
        }

        if (button) {
            button.disabled = false;
        }

        if (buttonText) {
            buttonText.textContent = "Analyze Location →";
        }

        if (form) {
            form.removeAttribute("aria-busy");
        }

    });

    const results = document.querySelector(".image-container");
    const error = document.querySelector(".error-message");

    if (results || error) {
        document.getElementById("detector").scrollIntoView({
            behavior: "instant"
        });
    }

});
