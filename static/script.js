document.addEventListener('DOMContentLoaded', () => {
    // Shared Elements
    const tabs = document.querySelectorAll('.tab');
    const tabContents = document.querySelectorAll('.tab-content');

    // Tab Switching Logic
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            // Remove active class from all
            tabs.forEach(t => t.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            // Add active class to clicked
            tab.classList.add('active');
            const targetId = tab.getAttribute('data-target');
            document.getElementById(targetId).classList.add('active');
        });
    });

    // ==========================================
    // SINGLE TEXT LOGIC
    // ==========================================
    const toggleAdvanced = document.getElementById('toggle-advanced');
    const advancedSettings = document.getElementById('advanced-settings');
    const singleForm = document.getElementById('predict-form');
    const singleSubmitBtn = document.getElementById('submit-btn');
    const singleBtnText = singleSubmitBtn.querySelector('span');
    const singleLoader = document.getElementById('loader');
    
    const resultPanel = document.getElementById('result-panel');
    const sentimentBadge = document.getElementById('sentiment-badge');
    const processedTextSpan = document.getElementById('processed-text');
    const probsContainer = document.getElementById('probs-container');

    toggleAdvanced.addEventListener('click', () => {
        toggleAdvanced.classList.toggle('open');
        advancedSettings.classList.toggle('open');
    });

    singleForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        singleSubmitBtn.disabled = true;
        singleBtnText.style.display = 'none';
        singleLoader.style.display = 'block';
        resultPanel.classList.add('hidden');
        
        const formData = new FormData(singleForm);
        const data = Object.fromEntries(formData.entries());
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data),
            });
            if (!response.ok) throw new Error('Server error: ' + response.statusText);
            const result = await response.json();
            showSingleResult(result);
        } catch (error) {
            alert("Error connecting to the AI: " + error.message);
        } finally {
            singleSubmitBtn.disabled = false;
            singleBtnText.style.display = 'block';
            singleLoader.style.display = 'none';
        }
    });

    function showSingleResult(result) {
        sentimentBadge.textContent = result.sentiment;
        sentimentBadge.className = 'result-badge'; 
        if (result.sentiment === 'Positive') sentimentBadge.classList.add('badge-positive');
        else if (result.sentiment === 'Negative') sentimentBadge.classList.add('badge-negative');
        else sentimentBadge.classList.add('badge-neutral');
        
        processedTextSpan.textContent = result.processed_text || '-';
        probsContainer.innerHTML = '';
        
        if (result.probabilities) {
            const colors = { 'Positive': 'var(--color-positive)', 'Negative': 'var(--color-negative)', 'Neutral': 'var(--color-neutral)' };
            for (const [cls, prob] of Object.entries(result.probabilities)) {
                const percent = (prob * 100).toFixed(1);
                const color = colors[cls] || 'var(--accent)';
                const row = document.createElement('div');
                row.className = 'prob-row';
                row.innerHTML = `
                    <div class="prob-label">${cls}</div>
                    <div class="prob-bar-bg"><div class="prob-bar-fill" style="width: 0%; background: ${color}"></div></div>
                    <div class="prob-percent">${percent}%</div>
                `;
                probsContainer.appendChild(row);
                setTimeout(() => row.querySelector('.prob-bar-fill').style.width = `${percent}%`, 50);
            }
        }
        resultPanel.classList.remove('hidden');
    }

    // ==========================================
    // BATCH CSV LOGIC
    // ==========================================
    const batchForm = document.getElementById('batch-form');
    const batchSubmitBtn = document.getElementById('batch-submit-btn');
    const batchBtnText = batchSubmitBtn.querySelector('span');
    const batchLoader = document.getElementById('batch-loader');
    const fileInput = document.getElementById('csv_file');
    const fileMsg = document.querySelector('.file-msg');
    
    let pieChartInstance = null;
    let barChartInstance = null;

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            fileMsg.textContent = fileInput.files[0].name;
            document.querySelector('.file-drop-area').classList.add('is-active');
        } else {
            fileMsg.textContent = 'or drag and drop your CSV file here';
            document.querySelector('.file-drop-area').classList.remove('is-active');
        }
    });

    batchForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (fileInput.files.length === 0) {
            alert("Please select a CSV file first.");
            return;
        }

        batchSubmitBtn.disabled = true;
        batchBtnText.style.display = 'none';
        batchLoader.style.display = 'block';
        document.getElementById('batch-result-panel').classList.add('hidden');

        const formData = new FormData();
        formData.append('csv_file', fileInput.files[0]);

        try {
            const response = await fetch('/predict_batch', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.error || response.statusText);
            }
            const result = await response.json();
            showBatchResult(result);
        } catch (error) {
            alert("Error processing CSV: " + error.message);
        } finally {
            batchSubmitBtn.disabled = false;
            batchBtnText.style.display = 'block';
            batchLoader.style.display = 'none';
        }
    });

    function showBatchResult(result) {
        document.getElementById('total-rows').textContent = result.total;
        document.getElementById('total-positive').textContent = result.counts['Positive'] || 0;
        document.getElementById('total-negative').textContent = result.counts['Negative'] || 0;

        document.getElementById('batch-result-panel').classList.remove('hidden');

        renderCharts(result.counts);
    }

    function renderCharts(counts) {
        const labels = ['Positive', 'Negative', 'Neutral'];
        const data = [counts['Positive'] || 0, counts['Negative'] || 0, counts['Neutral'] || 0];
        const bgColors = ['rgba(16, 185, 129, 0.7)', 'rgba(239, 68, 68, 0.7)', 'rgba(100, 116, 139, 0.7)'];
        const borderColors = ['#10b981', '#ef4444', '#64748b'];

        Chart.defaults.color = '#94a3b8';
        Chart.defaults.font.family = "'Inter', sans-serif";

        // Pie Chart
        const pieCtx = document.getElementById('pieChart').getContext('2d');
        if (pieChartInstance) pieChartInstance.destroy();
        pieChartInstance = new Chart(pieCtx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: data,
                    backgroundColor: bgColors,
                    borderColor: borderColors,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom' },
                    title: { display: true, text: 'Sentiment Distribution' }
                }
            }
        });

        // Bar Chart
        const barCtx = document.getElementById('barChart').getContext('2d');
        if (barChartInstance) barChartInstance.destroy();
        barChartInstance = new Chart(barCtx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Count',
                    data: data,
                    backgroundColor: bgColors,
                    borderColor: borderColors,
                    borderWidth: 1,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    title: { display: true, text: 'Sentiment Counts' }
                },
                scales: {
                    y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.1)' } },
                    x: { grid: { display: false } }
                }
            }
        });
    }
});
