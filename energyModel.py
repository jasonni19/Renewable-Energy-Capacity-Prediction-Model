from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,GridSearchCV, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv('energy.csv')
df = df.drop(columns=['Financial flows to developing countries (US $)','Land Area(Km2)','Latitude','Longitude'], errors='ignore')
df = df.dropna()

# Separate features and target before type selection
y = df['Renewable-electricity-generating-capacity-per-capita']
X = df.drop(columns=['Renewable-electricity-generating-capacity-per-capita'])

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

print(f"Numeric columns: {numeric_cols}")
print(f"Categorical columns: {categorical_cols}")

'''
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)

# Visualize correlation as heatmap

plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show() '''

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2, random_state=42)

# preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ],
    remainder='drop'
)

Pipeline_steps =[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression()) # use Linear Regression for the model
]

pipeline = Pipeline(steps = Pipeline_steps)

parameter_grid = {
    'regressor__fit_intercept': [True, False],
}
cv = KFold(n_splits=5, shuffle=True, random_state=42)

model = GridSearchCV(estimator=pipeline, param_grid = parameter_grid, cv=cv, n_jobs=-1, scoring='r2')
model.fit(X_train,y_train) # fit the model on training data

test_score = model.score(X_test, y_test)
print(f'Test Score (R^2): {test_score}')
print(f'Best parameters: {model.best_params_}')

y_pred = model.predict(X_test) # make predictions on test data
print(f'Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.4f}')
print(f'Root Mean Squared Error: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}')

joblib.dump(model, 'energyModel.pkl') # save the model

y_pred = model.predict(X_test)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Actual vs Predicted')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()