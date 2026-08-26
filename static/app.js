/**
 * SentiPulse AI — Commercial 3-Class Sentiment & Opinion Mining Frontend Engine
 * Supports: Positive (Green), Neutral (Amber), Negative (Red), Profanity & Aspect Intelligence
 */

const API_BASE = "";
let clerk = null;
let lastBatchData = null;
let authMode = 'signin';

let currentUser = JSON.parse(localStorage.getItem('sentipulse_user') || 'null');

document.addEventListener('DOMContentLoaded', () => {
    initClerkAuth();
    loadSamplePresets();
    setupEventListeners();
    updateUserAuthUI();
});

async function initClerkAuth() {
    try {
        if (window.Clerk) {
            clerk = window.Clerk;
            await clerk.load();
            if (clerk.user) {
                currentUser = {
                    name: clerk.user.firstName || clerk.user.username || 'Account',
                    email: clerk.user.primaryEmailAddress?.emailAddress || '',
                    provider: 'Clerk'
                };
            }
            updateUserAuthUI();
            clerk.addListener(({ user }) => {
                if (user) {
                    currentUser = {
                        name: user.firstName || user.username || 'Account',
                        email: user.primaryEmailAddress?.emailAddress || '',
                        provider: 'Clerk'
                    };
                } else {
                    currentUser = null;
                }
                updateUserAuthUI();
            });
        }
    } catch (e) {
        console.warn("Clerk Auth fallback mode:", e);
    }
}

function updateUserAuthUI() {
    const navAuthContainer = document.getElementById('nav-auth');
    if (!navAuthContainer) return;

    if (currentUser) {
        navAuthContainer.innerHTML = `
            <div style="display: flex; align-items: center; gap: 0.75rem; background: rgba(124, 58, 237, 0.15); border: 1px solid rgba(124, 58, 237, 0.3); padding: 0.4rem 0.9rem; border-radius: 30px;">
                <span style="font-size: 0.88rem; color: #f8fafc; font-weight: 600;">👤 ${escapeHtml(currentUser.name)}</span>
                <span style="color: #f472b6; font-size: 0.85rem; font-weight: 600; cursor: pointer;" onclick="handleSignOut()">Logout</span>
            </div>
        `;
    } else {
        navAuthContainer.innerHTML = `
            <button class="btn-text-nav" onclick="triggerSignIn()">Sign In</button>
            <button class="btn-primary-nav" onclick="triggerSignUp()">Start Free Trial</button>
        `;
    }
}

function triggerSignIn() {
    authMode = 'signin';
    setAuthModalUI('signin');
    openSaasAuthModal();
}

function triggerSignUp() {
    authMode = 'signup';
    setAuthModalUI('signup');
    openSaasAuthModal();
}

function openSaasAuthModal() {
    const modal = document.getElementById('saas-auth-modal');
    if (modal) modal.classList.remove('hidden');
}

function closeSaasAuthModal() {
    const modal = document.getElementById('saas-auth-modal');
    if (modal) modal.classList.add('hidden');
}

function setAuthModalUI(mode) {
    const title = document.getElementById('auth-modal-title');
    const subtitle = document.getElementById('auth-modal-subtitle');
    const submitBtnText = document.querySelector('#auth-submit-btn span');
    const toggleText = document.getElementById('auth-toggle-text');

    if (mode === 'signin') {
        if (title) title.textContent = 'Sign in to SentiPulse AI';
        if (subtitle) subtitle.textContent = 'Access real-time 3-class sentiment analytics';
        if (submitBtnText) submitBtnText.textContent = 'Sign In';
        if (toggleText) toggleText.innerHTML = `Don't have an account? <a href="javascript:void(0)" onclick="toggleAuthMode()">Sign up</a>`;
    } else {
        if (title) title.textContent = 'Create your SentiPulse AI account';
        if (subtitle) subtitle.textContent = 'Get 1,000 free API predictions every month';
        if (submitBtnText) submitBtnText.textContent = 'Create Account';
        if (toggleText) toggleText.innerHTML = `Already have an account? <a href="javascript:void(0)" onclick="toggleAuthMode()">Sign in</a>`;
    }
}

function toggleAuthMode() {
    authMode = authMode === 'signin' ? 'signup' : 'signin';
    setAuthModalUI(authMode);
}

function handleSaasAuthSubmit(event) {
    event.preventDefault();
    const email = document.getElementById('auth-email').value.trim();
    const username = email.split('@')[0] || 'User';

    currentUser = {
        name: username.charAt(0).toUpperCase() + username.slice(1),
        email: email,
        provider: 'Email'
    };
    localStorage.setItem('sentipulse_user', JSON.stringify(currentUser));

    showToast(`Welcome ${authMode === 'signin' ? 'back' : ''}, ${currentUser.name}! 🎉`);
    closeSaasAuthModal();
    updateUserAuthUI();
}

function simulateOAuthLogin(provider) {
    currentUser = {
        name: `${provider} User`,
        email: `user@${provider.toLowerCase()}.com`,
        provider: provider
    };
    localStorage.setItem('sentipulse_user', JSON.stringify(currentUser));

    showToast(`Successfully authenticated with ${provider}! 🚀`);
    closeSaasAuthModal();
    updateUserAuthUI();
}

function handleSignOut() {
    if (clerk && clerk.signOut) clerk.signOut();
    currentUser = null;
    localStorage.removeItem('sentipulse_user');
    updateUserAuthUI();
    showToast("Signed out successfully.");
}

function setupEventListeners() {
    const input = document.getElementById('playground-input');
    const charCount = document.getElementById('char-count');
    const analyzeBtn = document.getElementById('analyze-btn');

    if (input && charCount) {
        input.addEventListener('input', (e) => {
            charCount.textContent = `${e.target.value.length} characters`;
        });
    }

    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', runPlaygroundAnalysis);
    }
}

async function loadSamplePresets() {
    const container = document.getElementById('sample-pills');
    if (!container) return;

    try {
        const response = await fetch(`${API_BASE}/api/sample-reviews`);
        if (!response.ok) return;
        const samples = await response.json();

        container.innerHTML = '';
        samples.slice(0, 4).forEach((sample) => {
            const pill = document.createElement('button');
            pill.className = 'sample-chip';
            pill.textContent = `[${sample.expected_sentiment}] "${sample.text.substring(0, 42)}..."`;
            pill.onclick = () => {
                const input = document.getElementById('playground-input');
                if (input) {
                    input.value = sample.text;
                    document.getElementById('char-count').textContent = `${sample.text.length} characters`;
                }
            };
            container.appendChild(pill);
        });
    } catch (e) {
        console.warn("Failed to load samples:", e);
    }
}

function clearInput() {
    const input = document.getElementById('playground-input');
    if (input) {
        input.value = '';
        document.getElementById('char-count').textContent = '0 characters';
    }
}

async function runPlaygroundAnalysis() {
    const input = document.getElementById('playground-input');
    const text = input ? input.value.trim() : '';

    if (!text) {
        showToast("Please enter a customer review or feedback to analyze.");
        return;
    }

    const btn = document.getElementById('analyze-btn');
    const spinner = document.getElementById('analyze-spinner');
    if (btn) btn.disabled = true;
    if (spinner) spinner.classList.remove('hidden');

    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text })
        });

        if (!response.ok) throw new Error('API Prediction failed');
        const data = await response.json();

        renderPlaygroundOutput(data);
    } catch (err) {
        console.error(err);
        showToast("Failed to process prediction. Check connection.");
    } finally {
        if (btn) btn.disabled = false;
        if (spinner) spinner.classList.add('hidden');
    }
}

function renderPlaygroundOutput(data) {
    const emptyState = document.getElementById('empty-state');
    const resultDisplay = document.getElementById('result-display');
    const sentimentLabel = document.getElementById('sentiment-label');
    const sentimentPill = document.getElementById('sentiment-pill');
    const inferenceTime = document.getElementById('inference-time');
    const confPct = document.getElementById('confidence-pct');
    const confBar = document.getElementById('confidence-bar');
    const aspectGrid = document.querySelector('.aspect-grid');

    if (!resultDisplay) return;

    if (emptyState) emptyState.classList.add('hidden');
    resultDisplay.classList.remove('hidden');

    const sentiment = data.sentiment.toUpperCase();
    const isProfane = data.profanity_detected;

    if (sentiment === 'NEGATIVE') {
        sentimentLabel.textContent = isProfane ? 'HARSH NEGATIVE ⚠️' : 'NEGATIVE';
        sentimentPill.className = 'sentiment-pill negative';
    } else if (sentiment === 'NEUTRAL') {
        sentimentLabel.textContent = 'NEUTRAL';
        sentimentPill.className = 'sentiment-pill neutral';
    } else {
        sentimentLabel.textContent = 'POSITIVE';
        sentimentPill.className = 'sentiment-pill positive';
    }

    inferenceTime.textContent = data.processing_time_ms.toFixed(1);
    
    const pct = Math.round(data.confidence * 100);
    confPct.textContent = `${pct}%`;
    confBar.style.width = `${pct}%`;

    // Render Aspects
    if (aspectGrid && data.aspects) {
        aspectGrid.innerHTML = '';
        Object.entries(data.aspects).forEach(([key, val]) => {
            const formattedName = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            const isNeg = val.toLowerCase().includes('negative') || val.toLowerCase().includes('profane');
            const isNeu = val.toLowerCase().includes('neutral');
            const chip = document.createElement('div');
            chip.className = 'aspect-chip';
            chip.innerHTML = `
                <span class="chip-name">${formattedName}:</span>
                <span class="chip-score" style="color: ${isNeg ? '#ef4444' : isNeu ? '#f59e0b' : '#10b981'}; font-weight: 600;">${escapeHtml(val)}</span>
            `;
            aspectGrid.appendChild(chip);
        });

        if (data.profanity_detected && data.toxic_keywords && data.toxic_keywords.length > 0) {
            const profChip = document.createElement('div');
            profChip.className = 'aspect-chip';
            profChip.innerHTML = `
                <span class="chip-name">Toxic Tokens:</span>
                <span class="chip-score" style="color: #ef4444; font-weight: 700;">${escapeHtml(data.toxic_keywords.join(', '))}</span>
            `;
            aspectGrid.appendChild(profChip);
        }
    }
}

async function runBulkAnalysis() {
    const bulkInput = document.getElementById('bulk-input');
    const raw = bulkInput ? bulkInput.value : '';
    const reviews = raw.split('\n').map(r => r.trim()).filter(r => r.length > 0);

    if (reviews.length === 0) {
        showToast("Please enter at least one review per line for bulk processing.");
        return;
    }

    const btn = document.getElementById('bulk-analyze-btn');
    const spinner = document.getElementById('bulk-spinner');
    if (btn) btn.disabled = true;
    if (spinner) spinner.classList.remove('hidden');

    try {
        const response = await fetch(`${API_BASE}/api/predict/batch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reviews: reviews })
        });

        if (!response.ok) throw new Error('Bulk API failed');
        const data = await response.json();
        lastBatchData = data;

        renderBulkResults(data);
    } catch (err) {
        console.error(err);
        showToast("Bulk engine processing error.");
    } finally {
        if (btn) btn.disabled = false;
        if (spinner) spinner.classList.add('hidden');
    }
}

function renderBulkResults(data) {
    const container = document.getElementById('bulk-results');
    const tbody = document.getElementById('bulk-table-body');
    const kpiProcessed = document.getElementById('kpi-processed');
    const kpiPosPct = document.getElementById('kpi-pos-pct');
    const kpiThroughput = document.getElementById('kpi-throughput');

    if (!container || !tbody) return;

    tbody.innerHTML = '';
    let posCount = 0;

    data.results.forEach(item => {
        const sent = item.sentiment.toLowerCase();
        if (sent === 'positive') posCount++;
        const color = sent === 'positive' ? '#10b981' : sent === 'neutral' ? '#f59e0b' : '#ef4444';

        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${escapeHtml(item.text)}</td>
            <td><span style="color: ${color}; font-weight: 700;">${item.sentiment.toUpperCase()}</span></td>
            <td>${(item.confidence * 100).toFixed(1)}%</td>
        `;
        tbody.appendChild(row);
    });

    kpiProcessed.textContent = data.results.length;
    kpiPosPct.textContent = `${Math.round((posCount / data.results.length) * 100)}%`;
    kpiThroughput.textContent = `${data.reviews_per_second.toFixed(1)} / sec`;

    container.classList.remove('hidden');
}

function exportBatchCSV() {
    if (!lastBatchData || !lastBatchData.results) {
        showToast("Run a bulk batch stream first to export CSV data.");
        return;
    }

    let csvContent = "data:text/csv;charset=utf-8,Feedback Text,Sentiment Polarity,Confidence Score\n";
    lastBatchData.results.forEach(r => {
        const cleanText = `"${r.text.replace(/"/g, '""')}"`;
        csvContent += `${cleanText},${r.sentiment},${(r.confidence * 100).toFixed(2)}%\n`;
    });

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `sentipulse_export_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

async function initiateStripeCheckout(plan) {
    showToast(`Initializing Stripe Checkout for ${plan.toUpperCase()} plan...`);

    try {
        const response = await fetch(`${API_BASE}/api/create-checkout-session`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ plan: plan })
        });

        const data = await response.json();
        if (response.ok && data.url) {
            showToast(`Stripe Checkout Session created ($${data.plan.amount / 100}/mo). Redirecting...`);
            setTimeout(() => {
                window.location.href = data.url;
            }, 1500);
        } else {
            showToast("Failed to initialize Stripe checkout session.");
        }
    } catch (e) {
        console.error(e);
        showToast("Stripe API connection error.");
    }
}

function showToast(message) {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.textContent = message;

    container.appendChild(toast);
    setTimeout(() => {
        toast.remove();
    }, 4000);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
