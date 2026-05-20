document.addEventListener('DOMContentLoaded', function() {
    initSeverityChart();
    setInterval(refreshDashboard, 30000);
});

function initSeverityChart() {
    const ctx = document.getElementById('severityChart');
    if (!ctx) return;

    fetch('/api/dashboard/stats')
        .then(r => r.json())
        .then(data => {
            const dist = data.severity_distribution || {};
            new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: ['Normal', 'Watch', 'Alert', 'Danger', 'Critical'],
                    datasets: [{
                        data: [
                            dist.Normal || 0,
                            dist.Watch || 0,
                            dist.Alert || 0,
                            dist.Danger || 0,
                            dist.Critical || 0,
                        ],
                        backgroundColor: ['#28a745', '#ffc107', '#fd7e14', '#dc3545', '#721c24'],
                        borderWidth: 0,
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: { color: '#adb5bd', padding: 15 }
                        }
                    }
                }
            });
        });
}

function refreshDashboard() {
    fetch('/api/dashboard/stats')
        .then(r => r.json())
        .then(data => {
            const el = id => document.getElementById(id);
            if (el('stat-turbines')) el('stat-turbines').textContent = data.total_turbines;
            if (el('stat-faults')) el('stat-faults').textContent = data.active_faults;
            if (el('stat-tasks')) el('stat-tasks').textContent = data.open_tasks;
            if (el('stat-workers')) el('stat-workers').textContent = data.available_workers;
        })
        .catch(() => {});
}
