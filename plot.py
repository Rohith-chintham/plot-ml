import pandas as pd
import plotly.express as px
import gradio as gr
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Create a DataFrame for visualization
def get_plot():
    df = pd.DataFrame({
        'Actual Price': y_test,
        'Predicted Price': y_pred
    })

    fig = px.scatter(df, x='Actual Price', y='Predicted Price',
                     title='Actual vs Predicted Housing Prices (Interactive)',
                     labels={'x': 'Actual Price', 'y': 'Predicted Price'},
                     opacity=0.6)

    fig.update_traces(marker=dict(size=6, color='blue'))
    return fig

# Gradio interface
interface = gr.Interface(
    fn=get_plot,
    inputs=[],
    outputs=gr.Plot(label="Housing Price Plot"),
    title="California Housing Price Prediction",
    description="Click the button to view interactive Plotly chart of actual vs predicted prices."
)

interface.launch()
