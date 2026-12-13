import pandas as pd
import requests


def get_trek_details():

    print("NEPAL TREKKING INTELLIGENCE SYSTEM")

    start = input("Enter starting location: ")
    destination = input("Enter trekking destination: ")

    date = input("Enter planned trekking date: ")

    duration = int(input("Expected trekking duration (days): "))

    return start, destination, date, duration


def get_coordinates(destination):

    print("Finding coordinates for:", destination)


    return None


# 4. COLLECT WEATHER DATA

def get_weather(latitude, longitude, date):

    # Retrieve weather information
    # Using DHM or a suitable weather API

    print("Collecting weather information...")

    return None


# 5. COLLECT GEOGRAPHICAL DATA

def get_terrain(latitude, longitude):

    # Collect elevation, slope and terrain information

    print("Analyzing geographical conditions...")

    return None


# 6. COLLECT HISTORICAL DISASTER DATA

def get_disaster_data(latitude, longitude):

    # Retrieve historical landslide, flood
    # and other disaster records

    print("Checking historical disasters...")

    return None


# 7. PREDICT DISASTER RISK

def predict_risk(weather, terrain, disaster_data):

    # Load trained machine learning models
    # Predict individual hazard risks

    print("Analyzing potential disaster risks...")

    risk = {
        "landslide": "Unknown",
        "flood": "Unknown",
        "extreme_weather": "Unknown"
    }

    return risk


# 8. FIND ALTERNATIVE ROUTES

def optimize_route(start, destination, risk):

    # Find available trekking paths
    # Compare route accessibility and hazard exposure

    print("Searching for suitable trekking routes...")

    return None


# 9. GENERATE TREKKING PLAN

def generate_plan(start, destination, date,
                  duration, risk, route):

    # Pass verified data to an LLM
    # Generate a readable trekking itinerary

    print("Generating trekking itinerary...")

    return None


# 10. MAIN PROGRAM

def main():

    start, destination, date, duration = get_trek_details()

    coordinates = get_coordinates(destination)

    if coordinates is None:
        print("Location data unavailable.")
        return

    latitude, longitude = coordinates

    weather = get_weather(latitude, longitude, date)

    terrain = get_terrain(latitude, longitude)

    disasters = get_disaster_data(latitude, longitude)

    risk = predict_risk(weather, terrain, disasters)

    route = optimize_route(start, destination, risk)

    plan = generate_plan(
        start, destination, date,
        duration, risk, route
    )

    print("\nTREKKING PLAN:")
    print(plan)


if __name__ == "__main__":
    main()
