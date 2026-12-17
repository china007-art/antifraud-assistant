import pandas as pd, joblib
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
df=pd.read_csv('dataset.csv')
model=make_pipeline(
    make_union(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),lowercase=True,min_df=2,sublinear_tf=True),
               TfidfVectorizer(analyzer='word',ngram_range=(1,2),lowercase=True,sublinear_tf=True)),
    LogisticRegression(C=4,max_iter=2000,class_weight='balanced'))
print('CV accuracy (обучающий датасет):', cross_val_score(model,df.text,df.label,cv=5).mean().round(3))
model.fit(df.text,df.label)
t=pd.read_csv('test_messages.csv')
p=model.predict(t.text); pr=model.predict_proba(t.text)[:,1]
print('Независимый тест, accuracy:', accuracy_score(t.label,p))
print(confusion_matrix(t.label,p))
for txt,l,pp,q in zip(t.text,t.label,p,pr):
    if l!=pp: print('ОШИБКА',l,round(q,2),txt)
joblib.dump(model,'model.joblib')
