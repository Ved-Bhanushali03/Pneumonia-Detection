import gradio as gr
import joblib
import numpy as np

model = joblib.load("pneumonia_model.pkl")
le = joblib.load("label_encoder.pkl")

def predict(age, temp, hr, spo2, cough, chest_pain, fatigue, wbc):
    input_data = np.array([[age, temp, hr, spo2, cough, chest_pain, fatigue, wbc]])
    pred = model.predict(input_data)[0]
    return le.inverse_transform([pred])[0]

interface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="Temperature"),
        gr.Number(label="Heart Rate"),
        gr.Number(label="SpO2"),
        gr.Slider(0, 3, step=1, label="Cough Severity"),
        gr.Radio([0,1], label="Chest Pain"),
        gr.Radio([0,1], label="Fatigue"),
        gr.Number(label="WBC Count")
    ],
    outputs="text",
    title="Pneumonia Severity Predictor"
)

interface.launch()