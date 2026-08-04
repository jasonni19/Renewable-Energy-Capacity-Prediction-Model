from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,GridSearchCV, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
<<<<<<< HEAD
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
=======
>>>>>>> 0983c9cbefc3b890522692539c57555ba5ac3d5e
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
<<<<<<< HEAD
y = df['Renewable-electricity-generating-capacity-per-capita'] # variable to predict
=======
y = df['Renewable-electricity-generating-capacity-per-capita']
>>>>>>> 0983c9cbefc3b890522692539c57555ba5ac3d5e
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

models = [LinearRegression(), DecisionTreeRegressor(), RandomForestRegressor(), GradientBoostingRegressor()]

def get_param_grid(model):
        if isinstance(model, LinearRegression):
            return {
                'regressor__fit_intercept': [True, False],
                'regressor__n_jobs': [-1,1]
            }
        elif isinstance(model, DecisionTreeRegressor):
            return {
                'regressor__max_depth': [None, 5, 10, 20],
                'regressor__min_samples_split': [2, 5, 10],
                'regressor__min_samples_leaf': [1, 2, 4]
            }
        elif isinstance(model, RandomForestRegressor):
            return {
                'regressor__n_estimators': [100, 200, 300],
                'regressor__max_depth': [None, 5, 10, 20],
                'regressor__min_samples_split': [2, 5, 10],
                'regressor__min_samples_leaf': [1, 2, 4]
            }
        elif isinstance(model, GradientBoostingRegressor):
            return {
                'regressor__n_estimators': [100, 200, 300],
                'regressor__learning_rate': [0.1, 0.05, 0.01],
                'regressor__max_depth': [3, 5, 7]
            }
        else:
            raise ValueError("Unsupported model type")

for model in models:
    parameter_grid = get_param_grid(model)
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    cv = KFold(n_splits=5, shuffle=True, random_state=42) # define cross-validation strategy
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2', n_jobs=-1)
    
    model = GridSearchCV(estimator=pipeline, param_grid = parameter_grid, cv=cv, n_jobs=-1, scoring='r2') # find the best hyperparameters using grid search
    model.fit(X_train,y_train) # fit the model on training data
        
    test_score = model.score(X_test, y_test)
    print(f'Model Name: {model.estimator.named_steps["regressor"].__class__.__name__}')
    print('---------------------------------')
    print(f'Training Score (R^2): {np.mean(scores):.4f}')
    print(f'Test Score (R^2): {test_score:.4f}')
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
