Hello, this project is for educational purposes.
To make it work, you need to add the dataset located at:
Google Drive Link

in the folder model-pred-car-price..rar

Step 1) Extract the folder and add the file vehicle_price_prediction.csv to the project.
Step 2) Run the script XGBRegresor-log(price).py to train the machine learning model.
Step 3) Finally, run main.py to start the API.

This way, from Postman, using the POST method: http://127.0.0.1:8000/predict

and sending examples like the one below, you can make car price predictions:

{
  "make": "Toyota",
  "model": "Camry",
  "year": 2014,
  "mileage": 214715,
  "engine_hp": 119,
  "transmission": "Manual",
  "fuel_type": "Gasoline",
  "drivetrain": "FWD",
  "body_type": "Sedan",
  "owner_count": 3,
  "accident_history": "None",
  "seller_type": "Dealer",
  "condition": "Good",
  "trim": "Limited",
  "vehicle_age": 11,
  "brand_popularity": 0.039982
}
