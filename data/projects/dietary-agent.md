# AI Dietary & Fitness Assessment Agent

## Dietary Agent: overview
The AI Dietary & Fitness Assessment Agent accepts a user's photo, body measurements and health data. Users can upload a health report, type in their health details, or do both. It estimates body-composition indicators, flags nutrition and fitness gaps, and generates diet and exercise plans. A dietitian reviews the dietary profiles, the diet and exercise plans, and the photo results. The results are estimates, not medical advice.

## Dietary Agent: computer vision
The Dietary Agent's computer vision uses GPT-4o mini, a transformer model from OpenAI that accepts images and text, to analyze the user's photo.

## Dietary Agent: four-step photo analysis
The photo analysis runs in four steps. The first checks photo quality, such as lighting, angle and clothing. The second describes the photo. The third writes the analysis and action plan. The fourth turns the result into structured JSON.

## Dietary Agent: how it reduces wrong numbers
BMI, body-fat estimates and calorie targets are calculated in Python with formulas, not made up by the AI model. In the chat, code compares any BMI or body-fat figure the model states with the calculated value and corrects it if it is wrong.

## Dietary Agent: handling poor photos and bad output
The Dietary Agent rejects photos that are too unclear to analyze, gives a confidence score, and flags uncertain results for review. For dietary profiles, invalid model output is retried once, and known allergies are checked again in code.

## Dietary Agent: human review
A dietitian, who is a health and nutrition expert, reviews the dietary profiles, the diet and exercise plans, and the photo results. AI-generated dietary profiles start as pending until the dietitian approves them, rejects them or asks for changes.

## Dietary Agent: testing
The Dietary Agent has an evaluation set that tests areas such as food allergies and drug-food interactions.

## Dietary Agent: BMI checks by hand
Divyam also checked the photo results against BMI by hand, using sample photos from friends and free images from the internet. This was informal testing, not a clinical study.

## Dietary Agent: photo privacy
The app does not keep a user's photo after it has been processed. The photo is sent to the OpenAI API for analysis.

## Dietary Agent: technology
The Dietary Agent is built with Python, FastAPI and the OpenAI API, stores its data in SQL Server, and is containerized with Docker.
