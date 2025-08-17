from flask import g

def train_scheduling_classifer():
	from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
	from sklearn.naive_bayes import MultinomialNB
	
	# Get the training data
	trainingEmails = []
	resultSet = [] # sanitized
	for eachResult in resultSet:
		addObj = {}
		addObj['body'] = eachResult.body_text
		
		addObj['schedulingEmail'] = 'Not scheduling'
		if eachResult.is_about_scheduling:
			addObj['schedulingEmail'] = 'Scheduling'
		
		# Replace various times/dates with flags for the classifer
		addObj['body'] = add_flags(addObj['body'])
		
		trainingEmails.append(addObj)
		
	# Words to be ignored by the classifier
	stopwords = ['a','above','again','all','am','an','and','any', 'are', 'as','be','because','been',
		'before','being','below','both','but','by','cannot','could','did','do','does','doing','down',
		'each','few','for','further','had','has','have','having','he','her','here','hers','herself',
		'him','himself','his','how','i','if','in','into','is','it','its','itself','me','more','most',
		'my','myself','no','nor','not','of','off','on','once','only','or','other','ought','our','ours', 
		'ourselves','out','over','own','same','she','should','so','some','such','than','that','the', 
		'their','theirs','them','themselves','then','there','these','they','this','those','through', 
		'to','too','under','up','very','was','we','were','what','when','where','which','who','whom',
		'why','with','would','you','your','yours','yourself','yourselves']
		
	# Tokenize text
	count_vect = CountVectorizer(stop_words=stopwords)
	X_train_counts = count_vect.fit_transform([x['body'] for x in trainingEmails])

	# Translate from occurrences to frequencies
	tfidf_transformer = TfidfTransformer()
	X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
	
	# Train Naive Bayes model
	clf = MultinomialNB().fit(X_train_tfidf, [x['schedulingEmail'] for x in trainingEmails])
	
	# Save to session
	g.countVect = count_vect
	g.schedulingClassifer = clf
	
	return True
	
def add_flags(emailBody):
	import re
	
	emailBody = re.sub(r'\d{1,2}(:\d{2})?( )?(am|pm)', 'XXtimeflagXX', emailBody, flags=re.IGNORECASE) # 4:30pm, 4pm, 4 pm, 4 PM
	emailBody = re.sub(r'\d{1,2}:\d{2}', 'XXtimeflagXX', emailBody) # 4:30
	emailBody = re.sub(r'(((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\.?)|(january|february|march|april|may|june|july|august|september|october|november|december)) \d{1,2}', 'XXdateflagXX', emailBody, flags=re.IGNORECASE) # nov 2, Nov. 2, November 2
	emailBody = re.sub(r'\d{1,2}(st|nd|rd|th)', 'XXdateflagXX', emailBody, flags=re.IGNORECASE) # 1st, 2nd, 3rd, 4th, etc.
	emailBody = re.sub(r'\d{1,2}\/\d{1,2}', 'XXdateflagXX', emailBody, flags=re.IGNORECASE) # 11/2, 10/31, etc.
	emailBody = re.sub(r'(sunday|monday|tuesday|wednesday|thursday|friday|saturday)', 'XXdateflagXX', emailBody, flags=re.IGNORECASE) # Sunday, thursday, etc.
	emailBody = re.sub(r'(today|tomorrow|the day after|this week|next week)', 'XXdateflagXX', emailBody, flags=re.IGNORECASE) # today, tomorrow, the day after, this week, next week
	
	return emailBody

# Take in a string representing an email body
# Return whether or not the email is about scheduling
def check_scheduling(emailBody):
	from sklearn.feature_extraction.text import TfidfTransformer
	
	# Check to see if the classifier has been trained or not
	# If not, call the training method
	if getattr(g, 'schedulingClassifier', None) is None:
		train_scheduling_classifer()
	
	# Run the classifier on the email body
	X_test_counts = g.countVect.transform([add_flags(emailBody)])
	X_test_tfidf = TfidfTransformer().fit_transform(X_test_counts)
	predicted = g.schedulingClassifer.predict(X_test_tfidf)
	
	# Return
	if predicted[0] == 'Scheduling':
		return True
	return False