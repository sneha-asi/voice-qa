import { useState } from "react";

const STORAGE_KEY = "voice_qa_workspace_id";

export function useWorkspaceId() {
  const [workspaceId, setWorkspaceIdState] = useState(
    () => localStorage.getItem(STORAGE_KEY) || ""
  );

  const setWorkspaceId = (id: string) => {
    const trimmed = id.trim();
    localStorage.setItem(STORAGE_KEY, trimmed);
    setWorkspaceIdState(trimmed);
  };

  return { workspaceId, setWorkspaceId } as const;
}
