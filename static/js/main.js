const fileInput = document.getElementById("food_image");
const preview = document.getElementById("previewImage");
const uploadZone = document.getElementById("uploadZone");

if (fileInput && preview) {
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      preview.src = "";
      preview.classList.remove("visible");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      alert("Please choose an image smaller than 8 MB.");
      fileInput.value = "";
      return;
    }
    preview.src = URL.createObjectURL(file);
    preview.classList.add("visible");
  });
}
if (uploadZone) {
  uploadZone.addEventListener("dragover", e => {
    e.preventDefault();
    uploadZone.style.borderColor = "#527b52";
  });
  uploadZone.addEventListener("dragleave", () => {
    uploadZone.style.borderColor = "#c8d5c4";
  });
  uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    if (e.dataTransfer.files.length && fileInput) {
      fileInput.files = e.dataTransfer.files;
      fileInput.dispatchEvent(new Event("change"));
    }
  });
}
