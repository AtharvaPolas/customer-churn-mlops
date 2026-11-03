
const form = document.getElementById("churnForm");
const predictBtn = document.getElementById("predictBtn");

const result = document.getElementById("result");
const predictionText = document.getElementById("predictionText");
const probabilityText = document.getElementById("probabilityText");
const probabilityBar = document.getElementById("probabilityBar");
const errorMessage = document.getElementById("errorMessage");

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    result.classList.add("hidden");
    errorMessage.textContent = "";

    const formData = new FormData(form);
    const customerData = Object.fromEntries(formData.entries());

    customerData.SeniorCitizen = Number(customerData.SeniorCitizen);
    customerData.tenure = Number(customerData.tenure);
    customerData.MonthlyCharges = Number(customerData.MonthlyCharges);
    customerData.TotalCharges = Number(customerData.TotalCharges);

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(customerData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail
                ? JSON.stringify(data.detail)
                : "Prediction request failed.");
        }

        const probability = data.churn_probability * 100;

        predictionText.textContent =
            data.churn_prediction === "Yes"
                ? "Likely to Churn"
                : "Unlikely to Churn";

        probabilityText.textContent =
            `Churn Probability: ${probability.toFixed(2)}%`;

        probabilityBar.style.width = `${probability}%`;
        probabilityBar.style.background =
            data.churn_prediction === "Yes" ? "#dc6868" : "#16a36a";

        result.classList.remove("hidden");

    } catch (error) {
        errorMessage.textContent =
            "Error: " + error.message +
            ". Make sure the FastAPI server is running.";
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict Churn";
    }
});
