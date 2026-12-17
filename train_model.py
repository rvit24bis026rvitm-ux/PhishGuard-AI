import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

data = {
	"message": [
		"Congratulations you won a free prize click here",
		"Your bank account is blocked verify your details",
		"Urgent update your password immediately",
		"You have won 50000 claim your reward now",
		"Click this link to verify your bank account",
		"Your account will be suspended unless you act now",
		"Claim your free gift by clicking this link",
		"Send your OTP to receive your cash prize",
		"Your payment failed click here to retry",
		"Verify your account immediately to avoid closure",
		"You are selected for a free lottery prize",
		"Your package is waiting pay the delivery fee now",
		"Unusual login detected verify your identity here",
		"Congratulations claim your reward today",
		"Update your banking information using this link",
		"Limited offer claim your free voucher now",
		"Your account has a problem click to fix it",
		"Enter your password to unlock your account",
		"You won a lottery send your details",
		"Act now to avoid losing your account",
		"Please click this suspicious link to claim money",
		"Your card is blocked verify your PIN now",
		"Free mobile recharge claim immediately",
		"Your account needs urgent verification",
		"Send personal details to receive your reward",
		"Meeting is scheduled for tomorrow at 10 AM",
		"Your assignment submission deadline is Friday",
		"Thank you for attending today's meeting",
		"Your order has been delivered successfully",
		"Please find the attached project report",
		"Your appointment is confirmed for Monday",
		"The college library closes at 5 PM",
		"Your exam timetable is available on the portal",
		"The team meeting starts at 2 PM",
		"Your payment was received successfully",
		"Please submit your application before the deadline",
		"Your class schedule has been updated",
		"The workshop will begin tomorrow morning",
		"Thank you for your purchase",
		"Your parcel is out for delivery",
		"Please check your email for the meeting notes",
		"Your registration was successful",
		"The project presentation is scheduled for Friday",
		"Your attendance has been recorded",
		"The assignment marks are now available",
		"Please contact the office for further information",
		"Your subscription renewal is confirmed",
		"The examination hall ticket is available",
		"We received your feedback thank you",
		"Your order confirmation is attached",
		"The college event begins at 9 AM",
	],
	"label": [
		"PHISHING" if i < 25 else "LEGITIMATE" for i in range(51)
	],
}

df = pd.DataFrame(data)
X_train, X_test, y_train, y_test = train_test_split(
	df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

model = Pipeline([
	("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
	("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Model training completed!")
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

joblib.dump(model, "phishing_model.pkl")
print("Model saved successfully as phishing_model.pkl")
