import gradio as gr
import joblib

model = joblib.load("model.pkl")

def predict(a,b,c,d):
    pred = model.predict([[a,b,c,d]])
    return int(pred[0])

iface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Sepal Length"),
        gr.Number(label="Sepal Width"),
        gr.Number(label="Petal Length"),
        gr.Number(label="Petal Width")
    ],
    outputs="text",
    title="Iris Flower Classifier"
)

iface.launch()