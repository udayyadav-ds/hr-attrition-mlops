import pandas as pd, numpy as np, json, joblib, os, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

url = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
df = pd.read_csv(url)
print(f"Loaded: {df.shape}")

df.drop(columns=[c for c in ["EmployeeCount","Over18","StandardHours"] if c in df.columns], inplace=True)
df.to_csv("data/processed/cleaned_data.csv", index=False)

df["Attrition"] = df["Attrition"].map({"Yes":1,"No":0})
cat_cols = df.select_dtypes(include="object").columns.tolist()
binary_cols = [c for c in cat_cols if df[c].nunique()==2]
multi_cols  = [c for c in cat_cols if df[c].nunique()>2]
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])
df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

df["IncomePerYearExp"] = df["MonthlyIncome"]/(df["TotalWorkingYears"]+1)
df["AvgSatisfaction"]  = df[["JobSatisfaction","EnvironmentSatisfaction","RelationshipSatisfaction","WorkLifeBalance"]].mean(axis=1)
df["TenureRatio"]      = df["YearsAtCompany"]/(df["TotalWorkingYears"]+1)
df["PromotionLag"]     = df["YearsSinceLastPromotion"]/(df["YearsInCurrentRole"]+1)
df["IncomeLevelRatio"] = df["MonthlyIncome"]/(df["JobLevel"]*1000)

for col in ["MonthlyIncome","TotalWorkingYears","YearsAtCompany","DistanceFromHome","IncomePerYearExp"]:
    df[col] = np.log1p(df[col])

X = df.drop("Attrition",axis=1)
y = df["Attrition"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_s  = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

mi = mutual_info_classif(X_train_s, y_train, random_state=42)
mi_top = pd.DataFrame({"F":X_train.columns,"S":mi}).nlargest(20,"S")["F"].tolist()
rf = RandomForestClassifier(n_estimators=100,random_state=42,class_weight="balanced")
rf.fit(X_train_s,y_train)
rf_top = pd.DataFrame({"F":X_train.columns,"S":rf.feature_importances_}).nlargest(20,"S")["F"].tolist()
top = list(set(mi_top)|set(rf_top))

X_train_s[top].to_csv("data/processed/X_train.csv",index=False)
X_test_s[top].to_csv("data/processed/X_test.csv",index=False)
y_train.to_csv("data/processed/y_train.csv",index=False)
y_test.to_csv("data/processed/y_test.csv",index=False)
with open("data/processed/selected_features.json","w") as f:
    json.dump(top,f)

model = XGBClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,
                      scale_pos_weight=5,random_state=42,eval_metric="logloss",verbosity=0)
model.fit(X_train_s[top],y_train)
joblib.dump(model,"models/tuned_xgboost.pkl")

metrics = {"model_name":"XGBoost_Tuned","best_params":{"n_estimators":200,"max_depth":3,
           "learning_rate":0.05,"scale_pos_weight":5,"random_state":42,
           "eval_metric":"logloss","verbosity":0}}
with open("models/tuned_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)

print(f"Done - {len(top)} features")
print("Models:", os.listdir("models"))