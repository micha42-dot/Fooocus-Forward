// Use the pinned Gradio footer so the link sits alongside its API and branding links.
function addCreditsLink() {
    const gradioLink = gradioApp().querySelector('footer a.built-with');
    if (!gradioLink || gradioLink.parentElement.querySelector('#fooocus-credits-link')) {
        return;
    }
    const link = document.createElement('a');
    link.id = 'fooocus-credits-link';
    link.className = gradioLink.className;
    link.href = 'file=docs/credits.html';
    link.textContent = 'Credits & Licenses';
    gradioLink.after(link);
}

onUiLoaded(addCreditsLink);
onAfterUiUpdate(addCreditsLink);
