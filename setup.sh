#!/bin/bash

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup complete! Activate virtual environment with: source venv/bin/activate"
echo "Run the application with: python app.py"