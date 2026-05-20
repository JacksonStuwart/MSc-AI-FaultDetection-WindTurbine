document.addEventListener('DOMContentLoaded', function() {
    setInterval(checkNotifications, 15000);
});

function checkNotifications() {
    const badge = document.querySelector('.badge.bg-danger');
    if (!badge) return;
    const currentCount = parseInt(badge.textContent) || 0;

    fetch(window.location.pathname.includes('/portal') ? '/api/notifications/' + getUserId() + '?unread_only=true' : '')
        .then(r => r.json())
        .then(data => {
            if (data.length > currentCount) {
                location.reload();
            }
        })
        .catch(() => {});
}

function getUserId() {
    const meta = document.querySelector('meta[name="user-id"]');
    return meta ? meta.content : '0';
}
