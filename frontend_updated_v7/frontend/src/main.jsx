// frontend/src/main.jsx
import React from "react";
import ReactDOM from "react-dom/client";
import DataCleaningTool from "./DataCleaningTool";
//import "./index.css"; // optional: global styles if you have any

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <DataCleaningTool />
  </React.StrictMode>
);