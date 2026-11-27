import { defineRailway, github, project, service } from "railway/iac";
// This repository manages only its own resources in the environment. Other
// repositories export their own partial name.
// See https://docs.railway.com/infrastructure-as-code#multi-repo-projects
export const partial = "hamaka-web";
export default defineRailway(() => {
  const hamakaWeb = service("hamaka-web", {
    source: github("Mangoo0o/chatbot-v2"),
    build: { buildEnvironment: "V3", builder: "NIXPACKS" },
    start: "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}",
    healthcheck: "/api/health",
    healthcheckTimeout: 60,
    replicas: { "iad": 1 },
    deploy: { restartPolicyMaxRetries: 5 },
  });

  return project("hamaka-clinical-ai", {
    variables: { managed: false },
    resources: [hamakaWeb],
  });
});
