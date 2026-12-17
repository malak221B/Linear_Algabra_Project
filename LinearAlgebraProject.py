
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


# This function calculates the best values for the model parameters using the normal equation.
# It helps us find the line or curve that fits the given data as closely as possible.
def fit_normal_equations(X, y):
    """Solve the normal equations (X^T X) beta = X^T y."""
    return np.linalg.solve(X.T @ X, X.T @ y)


# This function measures how far the model's predictions are from the real values.
# It calculates the average of all squared differences.
# A smaller MSE means the predictions are closer to the actual values.
def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# This function tells us how well the model explains the data.
# R2 is usually between 0 and 1, and values closer to 1 mean a better fit.
def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot


# This function creates the columns needed for polynomial regression.
# For example, if the degree is 2, the columns will be: 1, x, and x squared.
def build_polynomial_matrix(x, degree):
    """Build design matrix with columns [1, x, x^2, ..., x^degree]."""
    return np.vander(x, degree + 1, increasing=True)


# ---------- 1. Least squares line ----------
print("1. LEAST SQUARES LINE")

# These are our input values (x) and their corresponding output values (y).
# We will use them to find the straight line that best represents the data.
x_line = np.arange(10, dtype=float)
y_line = np.array([2.5, 3.1, 1.8, 3.5, 2.2, 4.0, 3.8, 5.0, 4.5, 5.2])

# First, we calculate the slope of the line.
# The slope tells us how much y changes when x increases by one.
slope = np.sum((x_line - np.mean(x_line)) * (y_line - np.mean(y_line))) / np.sum(
    (x_line - np.mean(x_line)) ** 2
)

# The intercept is where the line crosses the y-axis.
# We calculate it using the average values of x and y.
intercept = np.mean(y_line) - slope * np.mean(x_line)

# Now we use the slope and intercept to calculate the predicted y values.
y_line_pred = slope * x_line + intercept

# We also build a matrix to represent the same line in matrix form.
# The first column contains ones for the intercept, and the second contains x values.
A_line = np.column_stack([np.ones_like(x_line), x_line])

# We calculate the line parameters again using the normal equation.
beta_line_ne = fit_normal_equations(A_line, y_line)

# We use NumPy's built-in least squares function to get the parameters too.
# This gives us another way to check our result.
beta_line_lstsq, _, _, _ = np.linalg.lstsq(A_line, y_line, rcond=None)

# Print the equation of the best-fit line and compare the two methods.
print(f"Line: y = {intercept:.2f} + {slope:.2f}x")
print(f"Normal eqs [b, m]: {beta_line_ne}, lstsq: {beta_line_lstsq}")

# SSE is the sum of squared differences between actual and predicted values.
# R2 gives us an idea of how well the line fits the data.
print(f"SSE = {np.sum((y_line - y_line_pred) ** 2):.2f}, R2 = {r_squared(y_line, y_line_pred):.2f}")

# Create a new figure to draw the results.
plt.figure()

# Show the original data points as dots.
plt.scatter(x_line, y_line, label="data")

# Draw the best-fit line calculated by our model.
plt.plot(x_line, y_line_pred, label="best-fit line")

# Draw vertical dotted lines to show the difference between actual and predicted values.
# These differences are called residuals.
plt.vlines(x_line, y_line_pred, y_line, linestyles="dotted", label="residuals")

plt.title("Least squares line")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()


# ---------- 2. Polynomial regression ----------
print("\n2. POLYNOMIAL REGRESSION")

# Set the random seed so we get the same random values every time we run the code.
np.random.seed(42)

# Generate 80 x values equally spaced between -3 and 3.
x_poly = np.linspace(-3, 3, 80)

# Create y values using a quadratic equation, then add some random noise.
# The noise makes the data look more realistic instead of perfectly following a curve.
y_poly = 0.6 * x_poly**2 - x_poly + np.random.normal(0, 0.6, 80)

# Split the data into training and testing sets.
# The model learns from the training data, then we check its performance on the test data.
x_train, x_test, y_train, y_test = train_test_split(
    x_poly, y_poly, test_size=0.25, random_state=42
)

# Create a figure to compare polynomial models with different degrees.
plt.figure()

# Display all original data points in gray.
plt.scatter(x_poly, y_poly, s=14, color="gray", label="data")

# Generate many x values to make the predicted curves look smooth when plotted.
x_grid = np.linspace(-3, 3, 300)

# Try three different polynomial degrees to see how each one fits the data.
# A higher degree gives the model more flexibility, but it can also overfit.
for degree in [1, 2, 12]:

    # Build the polynomial matrices for training, testing, and plotting.
    X_tr = build_polynomial_matrix(x_train, degree)
    X_te = build_polynomial_matrix(x_test, degree)
    X_gr = build_polynomial_matrix(x_grid, degree)

    # Train the model using the training data to find its polynomial coefficients.
    beta_poly = fit_normal_equations(X_tr, y_train)

    # Calculate the training error to see how well the model fits the data it learned from.
    train_mse = mean_squared_error(y_train, X_tr @ beta_poly)

    # Calculate the testing error to check how well the model handles data it has not seen before.
    test_mse = mean_squared_error(y_test, X_te @ beta_poly)

    # Print both errors so we can compare the performance of different polynomial degrees.
    print(f"Degree {degree:>2}: train MSE = {train_mse:.4f}, test MSE = {test_mse:.4f}")

    # Use the model to predict values for the smooth x grid, then draw its curve.
    plt.plot(x_grid, X_gr @ beta_poly, label=f"degree {degree}")

plt.title("Polynomial regression")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()


# Procedural 5-fold cross-validation to pick polynomial degree

# Divide the data into 5 groups (called folds).
# Each group will take its turn as the validation data, while the other 4 groups are used for training.
n_splits = 5
indices = np.arange(len(x_poly))
folds_idx = np.array_split(indices, n_splits)

# This dictionary will store the average validation error for each degree.
cv_errors = {}

# Test polynomial degrees from 1 to 10 to find which one works best.
for degree in range(1, 11):

    # We will collect the error from each of the 5 folds here.
    fold_mses = []

    # Repeat the process 5 times, using a different fold for validation each time.
    for k in range(n_splits):

        # Select the current fold as validation data.
        val_idx = folds_idx[k]

        # Combine the other 4 folds to create the training data.
        train_idx = np.concatenate([folds_idx[j] for j in range(n_splits) if j != k])

        # Build the polynomial matrices for the current training and validation data.
        X_k_tr = build_polynomial_matrix(x_poly[train_idx], degree)
        X_k_val = build_polynomial_matrix(x_poly[val_idx], degree)

        # Train the model using the 4 training folds.
        beta_k = fit_normal_equations(X_k_tr, y_poly[train_idx])

        # Test the model on the fold it has not seen and save its MSE.
        fold_mses.append(mean_squared_error(y_poly[val_idx], X_k_val @ beta_k))

    # Calculate the average error across all 5 folds for this degree.
    cv_errors[degree] = np.mean(fold_mses)

# Choose the degree with the smallest average validation error.
best_degree = min(cv_errors, key=cv_errors.get)
print(f"Best degree by 5-fold CV: {best_degree} (CV MSE = {cv_errors[best_degree]:.4f})")


# ---------- 3. Multiple linear regression ----------
print("\n3. MULTIPLE LINEAR REGRESSION")

# Each row represents one student.
# The columns contain: hours studied, previous score, and performance index.
data = np.array(
    [
        [7, 99, 91],
        [4, 82, 65],
        [8, 51, 45],
        [5, 52, 36],
        [7, 75, 66],
        [3, 78, 61],
    ],
    dtype=float,
)

# Use the first 4 students for training and the last 2 for testing.
train_data, test_data = data[:4], data[4:]

# Build the training matrix using a column of ones and the two input features.
# The column of ones is needed to calculate the intercept.
X_train_mlr = np.column_stack([np.ones(len(train_data)), train_data[:, :2]])

# Extract the actual performance index values for the training students.
y_train_mlr = train_data[:, 2]

# Prepare the test matrix in the same way as the training matrix.
X_test_mlr = np.column_stack([np.ones(len(test_data)), test_data[:, :2]])

# Get the actual performance index values for the test students.
y_test_mlr = test_data[:, 2]

# Train the multiple linear regression model using the normal equation.
beta_mlr = fit_normal_equations(X_train_mlr, y_train_mlr)

# Use NumPy's least squares function as another way to check the calculated coefficients.
beta_mlr_lstsq, _, _, _ = np.linalg.lstsq(X_train_mlr, y_train_mlr, rcond=None)

# Predict the performance index for the two students in the test set.
y_pred_mlr = X_test_mlr @ beta_mlr

# Print the model equation and compare its coefficients with the built-in method.
print(f"Model: y = {beta_mlr[0]:.4f} + {beta_mlr[1]:.4f}x1 + {beta_mlr[2]:.4f}x2")
print(f"lstsq check: {beta_mlr_lstsq}")

# Compare the actual and predicted values for each test student.
# The residual shows the difference between what really happened and what the model predicted.
for student_num, actual, pred_val in zip([5, 6], y_test_mlr, y_pred_mlr):
    residual = actual - pred_val
    print(
        f"Student {student_num}: actual = {actual:.1f}, "
        f"predicted = {pred_val:.4f}, residual = {residual:.4f}"
    )

# Calculate the average squared prediction error on the test data.
mlr_mse = mean_squared_error(y_test_mlr, y_pred_mlr)

# RMSE is the square root of MSE, so its value is in the same unit as the original predictions.
mlr_rmse = np.sqrt(mlr_mse)
print(f"Test MSE = {mlr_mse:.4f}, Test RMSE = {mlr_rmse:.4f}")


# Residual plot for MLR test set

# Calculate the residual for each test prediction.
residuals_mlr = y_test_mlr - y_pred_mlr

# Create a figure to visualize the residuals.
plt.figure()

# Plot the residuals against the predicted values.
plt.scatter(y_pred_mlr, residuals_mlr)

# Add a horizontal line at zero to make it easier to see whether predictions are above or below the actual values.
plt.axhline(0, linestyle="--")

plt.title("MLR test residuals vs. predicted values")
plt.xlabel("Predicted performance index")
plt.ylabel("Residual (actual - predicted)")

# Display all the figures we created above.
plt.show()
