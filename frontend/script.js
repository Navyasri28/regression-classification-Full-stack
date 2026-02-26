const API_BASE = 'http://localhost:8000/api';

// Global variables to hold chart instances so we can destroy them before redrawing
let regScatterChart = null;
let regFeatureChart = null;
let clfFeatureChart = null;
function showToast(message, isError = false) {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    if (isError) {
        toast.classList.add('error');
    } else {
        toast.classList.remove('error');
    }
    toast.classList.add('show');
    setTimeout(() => {
        toast.classList.remove('show');
    }, 3000);
}

function toggleLoading(btnId, loaderId, isLoading) {
    const btn = document.getElementById(btnId);
    const loader = document.getElementById(loaderId);
    const span = btn.querySelector('span');

    if (isLoading) {
        btn.disabled = true;
        span.style.display = 'none';
        loader.style.display = 'inline-block';
    } else {
        btn.disabled = false;
        span.style.display = 'inline';
        loader.style.display = 'none';
    }
}

function toggleDatasetInput(prefix) {
    const type = document.getElementById(`${prefix}-dataset-type`).value;
    const uploadGroup = document.getElementById(`${prefix}-upload-group`);
    if (type === 'upload') {
        uploadGroup.classList.remove('hidden');
    } else {
        uploadGroup.classList.add('hidden');
    }
}

async function trainRegression() {
    const datasetType = document.getElementById('reg-dataset-type').value;
    const modelType = document.getElementById('reg-model-type').value;

    const formData = new FormData();
    formData.append('dataset_type', datasetType);
    formData.append('model_type', modelType);

    if (datasetType === 'upload') {
        const fileInput = document.getElementById('reg-file');
        const targetCol = document.getElementById('reg-target-col').value;
        if (!fileInput.files.length || !targetCol) {
            showToast('Please select a CSV file and specify the target column', true);
            return;
        }
        formData.append('file', fileInput.files[0]);
        formData.append('target_col', targetCol);
    }

    toggleLoading('btn-train-reg', 'load-train-reg', true);
    try {
        const response = await fetch(`${API_BASE}/regression/train`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (response.ok && data.success) {
            const metrics = data.data.metrics;
            document.getElementById('reg-metrics-out').innerHTML =
                `Algorithm: ${data.data.model}\nFeatures Found: ${data.data.num_features}\n--- \nMSE: ${metrics.mse.toFixed(4)}\nR² Score: ${metrics.r2.toFixed(4)}\n\nExpected Input Layout: [${data.data.feature_names.slice(0, 3).join(', ')}${data.data.feature_names.length > 3 ? '...' : ''}]`;

            // Plot visualiztions
            const viz = data.data.visualizations;
            if (viz) {
                document.getElementById('reg-charts-container').style.display = 'block';
                plotRegScatter(viz.actual_vs_predicted.actual, viz.actual_vs_predicted.predicted);

                if (viz.feature_importance && viz.feature_importance.length > 0) {
                    document.getElementById('reg-feature-importance-wrapper').style.display = 'block';
                    plotFeatureImportance(viz.feature_importance, 'reg-feature-chart', regFeatureChart, (newChart) => regFeatureChart = newChart);
                } else {
                    document.getElementById('reg-feature-importance-wrapper').style.display = 'none';
                }
            } else {
                document.getElementById('reg-charts-container').style.display = 'none';
            }

            showToast('Regression model trained successfully');
        } else {
            throw new Error(data.detail || 'Training failed');
        }
    } catch (error) {
        showToast(error.message, true);
        document.getElementById('reg-metrics-out').textContent = 'Error during training.';
        document.getElementById('reg-charts-container').style.display = 'none';
    } finally {
        toggleLoading('btn-train-reg', 'load-train-reg', false);
    }
}

async function predictRegression() {
    const inputStr = document.getElementById('reg-predict-input').value;
    if (!inputStr) {
        showToast('Please enter features', true);
        return;
    }

    const features = inputStr.split(',').map(s => parseFloat(s.trim()));
    if (features.some(isNaN)) {
        showToast('Invalid input format', true);
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/regression/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features })
        });

        const data = await response.json();
        if (response.ok && data.success) {
            document.getElementById('reg-pred-out').textContent = `${data.prediction.toFixed(4)}`;
        } else {
            throw new Error(data.detail || 'Prediction failed');
        }
    } catch (error) {
        showToast(error.message, true);
    }
}

async function trainClassification() {
    const datasetType = document.getElementById('clf-dataset-type').value;
    const modelType = document.getElementById('clf-model-type').value;

    const formData = new FormData();
    formData.append('dataset_type', datasetType);
    formData.append('model_type', modelType);

    if (datasetType === 'upload') {
        const fileInput = document.getElementById('clf-file');
        const targetCol = document.getElementById('clf-target-col').value;
        if (!fileInput.files.length || !targetCol) {
            showToast('Please select a CSV file and specify the target column', true);
            return;
        }
        formData.append('file', fileInput.files[0]);
        formData.append('target_col', targetCol);
    }

    toggleLoading('btn-train-clf', 'load-train-clf', true);
    try {
        const response = await fetch(`${API_BASE}/classification/train`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (response.ok && data.success) {
            const metrics = data.data.metrics;
            document.getElementById('clf-metrics-out').innerHTML =
                `Algorithm: ${data.data.model}\nFeatures Found: ${data.data.num_features}\nClasses: ${data.data.num_classes}\n---\nAccuracy: ${(metrics.accuracy * 100).toFixed(2)}%\nPrecision: ${(metrics.precision * 100).toFixed(2)}%\nRecall: ${(metrics.recall * 100).toFixed(2)}%\n\nExpected Input Layout: [${data.data.feature_names.slice(0, 3).join(', ')}${data.data.feature_names.length > 3 ? '...' : ''}]`;

            // Render visualizations
            const viz = data.data.visualizations;
            if (viz) {
                document.getElementById('clf-charts-container').style.display = 'block';
                renderConfusionMatrix(viz.confusion_matrix, viz.classes);

                if (viz.feature_importance && viz.feature_importance.length > 0) {
                    document.getElementById('clf-feature-importance-wrapper').style.display = 'block';
                    plotFeatureImportance(viz.feature_importance, 'clf-feature-chart', clfFeatureChart, (newChart) => clfFeatureChart = newChart);
                } else {
                    document.getElementById('clf-feature-importance-wrapper').style.display = 'none';
                }
            } else {
                document.getElementById('clf-charts-container').style.display = 'none';
            }

            showToast('Classification model trained successfully');
        } else {
            throw new Error(data.detail || 'Training failed');
        }
    } catch (error) {
        showToast(error.message, true);
        document.getElementById('clf-metrics-out').textContent = 'Error during training.';
        document.getElementById('clf-charts-container').style.display = 'none';
    } finally {
        toggleLoading('btn-train-clf', 'load-train-clf', false);
    }
}

async function predictClassification() {
    const inputStr = document.getElementById('clf-predict-input').value;
    if (!inputStr) {
        showToast('Please enter features', true);
        return;
    }

    const features = inputStr.split(',').map(s => parseFloat(s.trim()));
    if (features.some(isNaN)) {
        showToast('Invalid input format', true);
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/classification/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features })
        });

        const data = await response.json();
        if (response.ok && data.success) {
            document.getElementById('clf-pred-out').textContent = `Class: ${data.prediction}`;
        } else {
            throw new Error(data.detail || 'Prediction failed');
        }
    } catch (error) {
        showToast(error.message, true);
    }
}

// === Visualization Functions === //

function plotRegScatter(actual, predicted) {
    const ctx = document.getElementById('reg-scatter-chart').getContext('2d');

    if (regScatterChart) {
        regScatterChart.destroy();
    }

    // Create perfect prediction line
    const minVal = Math.min(...actual, ...predicted);
    const maxVal = Math.max(...actual, ...predicted);

    regScatterChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [{
                label: 'Actual vs Predicted',
                data: actual.map((act, i) => ({ x: act, y: predicted[i] })),
                backgroundColor: 'rgba(54, 162, 235, 0.6)',
                borderColor: 'rgba(54, 162, 235, 1)',
                pointRadius: 4
            },
            {
                type: 'line',
                label: 'Perfect Prediction',
                data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
                borderColor: 'rgba(255, 99, 132, 1)',
                borderWidth: 2,
                fill: false,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            scales: {
                x: {
                    title: { display: true, text: 'Actual Values', color: '#e0e0e0' },
                    ticks: { color: '#e0e0e0' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                },
                y: {
                    title: { display: true, text: 'Predicted Values', color: '#e0e0e0' },
                    ticks: { color: '#e0e0e0' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                }
            },
            plugins: {
                legend: {
                    labels: { color: '#e0e0e0' }
                }
            }
        }
    });

    // Make chart canvas styling match background slightly
    Chart.defaults.color = '#e0e0e0';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.1)';
}

function plotFeatureImportance(importances, canvasId, chartInstance, setChartInstance) {
    const ctx = document.getElementById(canvasId).getContext('2d');

    if (chartInstance) {
        chartInstance.destroy();
    }

    const labels = importances.map(i => i.feature);
    const data = importances.map(i => i.importance);

    const newChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Feature Importance',
                data: data,
                backgroundColor: 'rgba(75, 192, 192, 0.6)',
                borderColor: 'rgba(75, 192, 192, 1)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            indexAxis: 'y', // horizontal bar chart
            scales: {
                x: {
                    ticks: { color: '#e0e0e0' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                },
                y: {
                    ticks: { color: '#e0e0e0' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });

    setChartInstance(newChart);
}

function renderConfusionMatrix(matrix, classes) {
    const container = document.getElementById('clf-confusion-matrix');
    container.innerHTML = '';

    // Create a styled table for the confusion matrix
    const table = document.createElement('table');
    table.style.width = '100%';
    table.style.borderCollapse = 'collapse';
    table.style.marginTop = '10px';
    table.style.textAlign = 'center';
    table.style.color = 'var(--text-color)';

    // Header row (Predicted classes)
    const headerRow = document.createElement('tr');
    headerRow.innerHTML = '<th>Actual \\ Predicted</th>' + classes.map(c => `<th style="border-bottom: 2px solid var(--primary-color); padding: 5px;">${c}</th>`).join('');
    table.appendChild(headerRow);

    // Data rows (Actual classes)
    matrix.forEach((row, rowIndex) => {
        const tr = document.createElement('tr');

        // Actual class label
        const th = document.createElement('th');
        th.style.borderRight = '2px solid var(--primary-color)';
        th.style.padding = '5px';
        th.textContent = classes[rowIndex];
        tr.appendChild(th);

        // Matrix values
        row.forEach((value, colIndex) => {
            const td = document.createElement('td');
            td.style.padding = '8px';
            td.style.border = '1px solid rgba(255,255,255,0.1)';
            td.textContent = value;

            // Highlight diagonal (correct predictions)
            if (rowIndex === colIndex) {
                td.style.backgroundColor = 'rgba(46, 204, 113, 0.2)'; // semi-transparent green
                td.style.fontWeight = 'bold';
            }

            tr.appendChild(td);
        });

        table.appendChild(tr);
    });

    container.appendChild(table);
}
