// Social Media Viral Predictor - Client-side JavaScript

document.addEventListener('DOMContentLoaded', function () {
    // Load model info on page load
    loadModelInfo();

    // Initialize tabs
    initializeTabs();

    // Initialize form
    initializeForm();

    // Initialize batch upload
    initializeBatchUpload();
});

// Load Model Information
function loadModelInfo() {
    fetch('/model-info')
        .then(response => response.json())
        .then(data => {
            if (data.metrics) {
                document.getElementById('modelAccuracy').textContent =
                    (data.metrics.accuracy * 100).toFixed(1) + '%';
                document.getElementById('modelRocAuc').textContent =
                    data.metrics.roc_auc.toFixed(3);
            }
        })
        .catch(error => {
            console.error('Error loading model info:', error);
            document.getElementById('modelAccuracy').textContent = 'N/A';
            document.getElementById('modelRocAuc').textContent = 'N/A';
        });
}

// Tab Navigation
function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            // Remove active class from all tabs
            tabButtons.forEach(btn => btn.classList.remove('active'));
            tabContents.forEach(content => content.classList.remove('active'));

            // Add active class to clicked tab
            button.classList.add('active');
            const tabId = button.getAttribute('data-tab') + '-tab';
            document.getElementById(tabId).classList.add('active');
        });
    });
}

// Form Initialization and Submission
function initializeForm() {
    const form = document.getElementById('predictionForm');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Collect form data
        const formData = new FormData(form);
        const data = {};

        formData.forEach((value, key) => {
            data[key] = value;
        });

        // Show loading
        showLoading(true);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (response.ok) {
                displayResults(result);
            } else {
                alert('Error: ' + (result.error || 'Prediction failed'));
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Error making prediction. Please try again.');
        } finally {
            showLoading(false);
        }
    });
}

// Display Prediction Results
function displayResults(result) {
    const resultsCard = document.getElementById('resultsCard');
    const resultStatus = document.getElementById('resultStatus');
    const statusIcon = document.getElementById('statusIcon');
    const statusText = document.getElementById('statusText');
    const meterFill = document.getElementById('meterFill');
    const meterPercentage = document.getElementById('meterPercentage');
    const confidenceValue = document.getElementById('confidenceValue');
    const detailsGrid = document.getElementById('detailsGrid');

    // Update status
    const isViral = result.is_viral;
    const probability = result.viral_probability * 100;

    if (isViral) {
        resultStatus.classList.remove('not-viral');
        statusIcon.textContent = '✨';
        statusText.textContent = 'Will Go Viral!';
    } else {
        resultStatus.classList.add('not-viral');
        statusIcon.textContent = '📉';
        statusText.textContent = 'Not Likely to Go Viral';
    }

    // Update meter
    meterFill.style.width = probability + '%';
    meterPercentage.textContent = probability.toFixed(1) + '%';

    // Update confidence
    confidenceValue.textContent = (result.confidence * 100).toFixed(1) + '%';

    // Update details
    detailsGrid.innerHTML = `
        <div class="detail-item">
            <span class="detail-label">Platform</span>
            <span class="detail-value">${result.input.platform}</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Content Type</span>
            <span class="detail-value">${result.input.content_type}</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Followers</span>
            <span class="detail-value">${parseInt(result.input.follower_count).toLocaleString()}</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Hashtags</span>
            <span class="detail-value">${result.input.hashtag_count}</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Post Length</span>
            <span class="detail-value">${result.input.post_length} chars</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Sentiment</span>
            <span class="detail-value">${(result.input.sentiment_score * 100).toFixed(0)}%</span>
        </div>
    `;

    // Show results
    resultsCard.style.display = 'block';
    resultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Batch Upload Initialization
function initializeBatchUpload() {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('csvFile');
    const fileInfo = document.getElementById('fileInfo');
    const fileName = document.getElementById('fileName');
    const removeFile = document.getElementById('removeFile');
    const uploadBtn = document.getElementById('uploadBtn');

    // Click to upload
    uploadZone.addEventListener('click', () => {
        fileInput.click();
    });

    // Drag and drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.style.borderColor = '#818cf8';
        uploadZone.style.background = 'rgba(99, 102, 241, 0.1)';
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.style.borderColor = 'rgba(255, 255, 255, 0.2)';
        uploadZone.style.background = 'none';
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.style.borderColor = 'rgba(255, 255, 255, 0.2)';
        uploadZone.style.background = 'none';

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Remove file
    removeFile.addEventListener('click', () => {
        fileInput.value = '';
        fileInfo.style.display = 'none';
        uploadBtn.style.display = 'none';
        uploadZone.style.display = 'block';
    });

    // Upload button
    uploadBtn.addEventListener('click', handleBatchUpload);

    function handleFileSelect(file) {
        if (!file.name.endsWith('.csv')) {
            alert('Please select a CSV file');
            return;
        }

        fileName.textContent = file.name;
        fileInfo.style.display = 'flex';
        uploadBtn.style.display = 'flex';
        uploadZone.style.display = 'none';
    }

    async function handleBatchUpload() {
        const file = fileInput.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append('file', file);

        showLoading(true);

        try {
            const response = await fetch('/predict-batch', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (response.ok) {
                displayBatchResults(result);
            } else {
                alert('Error: ' + (result.error || 'Batch prediction failed'));
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Error processing batch. Please try again.');
        } finally {
            showLoading(false);
        }
    }
}

// Display Batch Results
function displayBatchResults(result) {
    const batchResultsCard = document.getElementById('batchResultsCard');
    const stats = result.stats;

    // Update statistics
    document.getElementById('totalPosts').textContent = stats.total_posts;
    document.getElementById('viralPosts').textContent = stats.predicted_viral;
    document.getElementById('notViralPosts').textContent = stats.predicted_not_viral;
    document.getElementById('avgProb').textContent = (stats.avg_viral_probability * 100).toFixed(1) + '%';

    // Update top posts list
    const topPostsList = document.getElementById('topPostsList');
    topPostsList.innerHTML = result.top_posts.map((post, index) => `
        <div class="post-item">
            <span class="post-rank">#${index + 1}</span>
            <div class="post-info">
                <span class="post-badge">${post.platform}</span>
                <span class="post-badge">${post.content_type}</span>
            </div>
            <span class="post-probability">${(post.viral_probability * 100).toFixed(1)}%</span>
            <span class="post-status ${post.predicted_viral ? 'viral' : ''}">
                ${post.predicted_viral ? '✨ Viral' : 'Not Viral'}
            </span>
        </div>
    `).join('');

    // Show results
    batchResultsCard.style.display = 'block';
    batchResultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Loading Overlay
function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.classList.add('active');
    } else {
        overlay.classList.remove('active');
    }
}
