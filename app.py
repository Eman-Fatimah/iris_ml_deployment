import streamlit as st
import torch
import torch.nn as nn
import numpy as np

# Re-define the same model structure
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Load the saved model
model = SimpleNet()
model.load_state_dict(torch.load("simple_model.pth", map_location=torch.device("cpu")))
model.eval()

st.title("Iris Flower Classifier 🌸")
st.write("Enter the features to predict the flower type.")

# User inputs
s_length = st.number_input("Sepal Length", 0.0, 10.0, 5.0)
s_width = st.number_input("Sepal Width", 0.0, 10.0, 3.5)
p_length = st.number_input("Petal Length", 0.0, 10.0, 1.4)
p_width = st.number_input("Petal Width", 0.0, 10.0, 0.2)

if st.button("Predict"):
    input_data = torch.FloatTensor([[s_length, s_width, p_length, p_width]])
    prediction = torch.argmax(model(input_data), dim=1).item()
    flower_types = ['Setosa', 'Versicolor', 'Virginica']

    st.success(f"The predicted flower is: **{flower_types[prediction]}**")
