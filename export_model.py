# Экспорт обученной модели scikit-learn в JSON для работы в браузере
import csv, json, numpy as np
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
rows=list(csv.DictReader(open('dataset.csv',encoding='utf-8')))
X=[r['text'] for r in rows]; y=[int(r['label']) for r in rows]
model=make_pipeline(make_union(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True),
                               TfidfVectorizer(analyzer='word',ngram_range=(1,2),sublinear_tf=True)),
                    LogisticRegression(C=4,max_iter=2000,class_weight='balanced'))
model.fit(X,y)
union=model.steps[0][1]; lr=model.steps[1][1]
coef=lr.coef_[0]; off=0; out={'intercept':float(lr.intercept_[0])}
for name,vec in union.transformer_list:
    voc=vec.vocabulary_; n=len(voc)
    c=coef[off:off+n]; off+=n
    out[vec.analyzer]={g:[round(float(vec.idf_[i]),4),round(float(c[i]),4)] for g,i in voc.items()}
json.dump(out,open('model.json','w',encoding='utf-8'),ensure_ascii=False,separators=(',',':'))
import os; print('features',sum(len(out[k]) for k in ('char_wb','word')),'size KB',os.path.getsize('model.json')//1024)
t=list(csv.DictReader(open('test_messages.csv',encoding='utf-8')))
json.dump([[r['text'],float(model.predict_proba([r['text']])[0][1])] for r in t],open('/tmp/py_probs.json','w'),ensure_ascii=False)
