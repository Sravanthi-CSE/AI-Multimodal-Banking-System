# Bank AI Project

An AI-powered banking system for customer deposit prediction and analysis using machine learning and multimodal inputs.

## 🚀 Features

- **Customer Deposit Prediction**: Machine learning model to predict customer deposit likelihood
- **Multimodal Analysis**: Combines ML predictions with text sentiment and image analysis
- **Interactive Dashboard**: Real-time analytics and visualizations
- **Smart Chatbot**: Automated responses for common banking queries
- **Streamlit Web App**: User-friendly interface for customer analysis

## 📊 Dataset

The project uses the Bank Marketing dataset containing customer information including:
- Age, job, marital status, education
- Account balance, housing loan status
- Contact information and campaign details
- Deposit subscription outcome

## 🛠 Installation

1. Clone the repository:
```bash
git clone https://github.com/Sravanthi-CSE/AI-Multimodal-Banking-System.git
cd AI-Multimodal-Banking-System
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Train the model (optional - pre-trained models included):
```bash
python main.py
```

## 🎯 Usage

### Running the Web App

```bash
streamlit run app/app.py
```

Navigate to `http://localhost:8501` in your browser.

### Features Overview

1. **Customer Analysis Tab**:
   - Input customer details (age, balance, call duration)
   - Add customer message for sentiment analysis
   - Optional image upload for multimodal signals
   - Get AI-powered deposit probability prediction

2. **Dashboard Tab**:
   - View analytics of analyzed customers
   - Charts showing potential customer distribution
   - Age vs balance correlations

3. **Chatbot Tab**:
   - Ask questions about loans, deposits, interest rates
   - Get automated banking advice

## 📈 Model Performance

- **Algorithm**: Logistic Regression
- **Accuracy**: ~80-85% (varies with dataset)
- **Features**: Age, balance, duration, and categorical variables

## 🏗 Project Structure

```
bank-ai-project/
├── main.py                 # Model training script
├── app/
│   └── app.py             # Streamlit web application
├── data/
│   └── bank.csv           # Banking dataset
├── models/                # Saved ML models and scalers
└── src/                   # Additional source files
```

## 📋 Requirements

- Python 3.8+
- pandas
- scikit-learn
- streamlit
- matplotlib
- joblib

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

For questions or support, please open an issue on GitHub.