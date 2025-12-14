import * as tf from "@tensorflow/tfjs";

// --- 1. ABSTRACTION & INHERITANCE (Induk) ---
// Ini bertindak sebagai "Abstract Class" atau "Interface"
class BaseClassifier {
  constructor() {
    if (this.constructor === BaseClassifier) {
      throw new Error(
        "Abstract class 'BaseClassifier' cannot be instantiated directly."
      );
    }
    this.model = null;
    this.metadata = null;
    this.listeners = {};
  }

  // Event System (Bisa diwariskan ke anak)
  on(event, callback) {
    if (!this.listeners[event]) this.listeners[event] = [];
    this.listeners[event].push(callback);
  }

  emit(event, data) {
    if (this.listeners[event]) {
      this.listeners[event].forEach((callback) => callback(data));
    }
  }

  // Abstract Method (Harus di-override oleh anak -> Polymorphism)
  async loadModel() {
    throw new Error("Method 'loadModel()' must be implemented.");
  }

  // Abstract Method (Harus di-override oleh anak -> Polymorphism)
  async predict(input) {
    throw new Error("Method 'predict()' must be implemented.");
  }
}

// --- 2. INHERITANCE (Anak) ---
// HerbalClassifier mewarisi sifat dari BaseClassifier
class HerbalClassifier extends BaseClassifier {
  constructor() {
    super(); // Memanggil constructor induk
    this.isLoading = false;
    this.loadingProgress = 0;

    // Inisialisasi listener spesifik
    this.listeners = {
      onLoadStart: [],
      onLoadProgress: [],
      onLoadComplete: [],
      onLoadError: [],
      onPredictStart: [],
      onPredictComplete: [],
      onPredictError: [],
    };
  }

  // --- 3. POLYMORPHISM (Override Method) ---
  // Kita menimpa metode loadModel milik induk dengan logika nyata
  async loadModel() {
    try {
      // --- 4. EXCEPTION HANDLING ---
      this.isLoading = true;
      this.emit("onLoadStart", { message: "Memulai loading model..." });

      this.loadingProgress = 10;
      this.emit("onLoadProgress", { progress: 10 });

      // Load model
      this.model = await tf.loadLayersModel("/model/model.json");

      this.loadingProgress = 60;
      this.emit("onLoadProgress", { progress: 60 });

      // Load metadata
      const metadataRes = await fetch("/model/metadata.json");
      this.metadata = await metadataRes.json();

      this.loadingProgress = 100;
      this.emit("onLoadProgress", { progress: 100 });

      console.log("Model AI berhasil dimuat! (Polymorphism Applied)");

      this.isLoading = false;
      this.emit("onLoadComplete", {
        message: "Model berhasil dimuat!",
        classes: this.metadata.labels,
      });

      return true;
    } catch (error) {
      this.isLoading = false;
      this.loadingProgress = 0;
      console.error("Gagal memuat model.", error);
      this.emit("onLoadError", {
        error: error.message,
        message: "Gagal memuat model AI",
      });
      return false;
    }
  }

  // --- 3. POLYMORPHISM (Override Method) ---
  // Kita menimpa metode predict milik induk
  async predict(imageElement) {
    if (!this.model) {
      this.emit("onPredictError", { message: "Model belum dimuat!" });
      return null;
    }

    try {
      // --- 4. EXCEPTION HANDLING ---
      this.emit("onPredictStart", { message: "Menganalisis gambar..." });

      // Enkapsulasi logika TensorFlow
      const tensor = tf.browser
        .fromPixels(imageElement)
        .resizeNearestNeighbor([224, 224])
        .toFloat()
        .expandDims()
        .div(255.0);

      await new Promise((resolve) => setTimeout(resolve, 1000)); // Simulasi delay

      const predictions = await this.model.predict(tensor).data();
      tensor.dispose(); // Cleanup memori

      const maxPrediction = Math.max(...predictions);
      const classIndex = predictions.indexOf(maxPrediction);

      const result = {
        plantName: this.metadata.labels[classIndex],
        confidence: (maxPrediction * 100).toFixed(2),
        allPredictions: predictions
          .map((pred, idx) => ({
            label: this.metadata.labels[idx],
            confidence: (pred * 100).toFixed(2),
          }))
          .sort((a, b) => b.confidence - a.confidence),
      };

      this.emit("onPredictComplete", result);
      return result;
    } catch (error) {
      console.error("Error during prediction:", error);
      this.emit("onPredictError", {
        error: error.message,
        message: "Gagal menganalisis gambar",
      });
      return null;
    }
  }
}

// Singleton Pattern (Hanya satu instance)
export default new HerbalClassifier();
