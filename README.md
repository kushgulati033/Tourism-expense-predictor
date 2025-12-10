# Trip Budget Predictor 💼🌍

A machine learning-powered web application built with Streamlit that predicts the total cost of your trip based on various factors like age, budget, trip type, and duration.

## Features

- **Interactive UI**: Modern gradient design with smooth animations and card-based layout
- **ML-Powered Predictions**: Uses a trained polynomial regression model to estimate trip costs
- **User-Friendly Inputs**: Simple form with dropdowns and number inputs for easy data entry
- **Real-Time Predictions**: Get instant cost estimates with a single button click

## Prerequisites

Before running the application, ensure you have the following installed:

- Python 3.7 or higher
- pip (Python package manager)

## Installation

1. Clone or download this repository to your local machine

2. Install the required dependencies:

```bash
pip install streamlit pandas numpy scikit-learn
```

## Required Files

Make sure you have the following files in your project directory:

- `app.py` - Main Streamlit application
- `linear_model.pkl` - Trained ML model file containing:
  - Trained regression model
  - Feature scaler
  - Polynomial transformer
  - Training column names

## Usage

1. Navigate to the project directory in your terminal

2. Run the Streamlit app:

```bash
streamlit run app.py
```

3. The app will open in your default web browser (usually at `http://localhost:8501`)

4. Fill in the required information:
   - **Age**: Your age (10-100 years)
   - **Gender**: Male or Female
   - **Current Status**: Student, Working, or Other
   - **Monthly Budget**: Your monthly budget in ₹
   - **Trip Type**: Friends trip, Family trip, or Solo
   - **Mode of Travel**: Bus, Train, Car, Bike, or Other
   - **Number of Days**: Trip duration (1-30 days)

5. Click the "Predict Trip Budget 💰" button to get your estimated trip cost

## Model Information

The application uses a polynomial regression model that has been trained on historical trip data. The model pipeline includes:

1. **Feature Engineering**: One-hot encoding for categorical variables
2. **Scaling**: StandardScaler for numerical normalization
3. **Polynomial Features**: Creating interaction terms for better predictions
4. **Linear Regression**: Final prediction model

## Project Structure

```
project/
│
├── app.py                 # Main Streamlit application
├── linear_model.pkl       # Serialized ML model and preprocessing objects
└── README.md             # This file
```

## Customization

You can customize the app's appearance by modifying the CSS in the `st.markdown()` section of `app.py`. The current design features:

- Purple gradient background
- Glassmorphism card effects
- Smooth hover animations
- Gradient buttons and prediction box

## Technical Details

- **Framework**: Streamlit
- **ML Libraries**: scikit-learn, pandas, numpy
- **Model Type**: Polynomial Regression with feature scaling
- **Data Processing**: One-hot encoding for categorical variables

## Troubleshooting

**Model file not found error:**
- Ensure `linear_model.pkl` is in the same directory as `app.py`

**Import errors:**
- Verify all required packages are installed: `pip install streamlit pandas numpy scikit-learn`

**Prediction errors:**
- Check that the model file contains all required objects (model, scaler, poly, columns)

## Future Enhancements

- Add accommodation cost breakdown
- Include destination-specific predictions
- Implement user authentication and trip history
- Add data visualization for budget comparison
- Support for multiple currencies

## License

This project is open source and available for educational and personal use.

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page if you want to contribute.

---

**Built with ❤️ using Streamlit and Machine Learning**
