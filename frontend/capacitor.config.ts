import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "io.github.satyamjha108.edgevision",
  appName: "Edge Vision MLOps",
  webDir: "dist",
  server: {
    androidScheme: "https",
  },
};

export default config;
