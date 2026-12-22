"use client";

import { useEffect, useState } from "react";
import { transient } from "./api";
import { POLL_MS, TRIES } from "./progress";

export type Poll = "moving" | "stuck" | null;

export function useRemote<T>(load: (() => Promise<T>) | null, key: string, poll: (data: T) => Poll = () => null) {
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>({
    data: null,
    error: null,
    loading: false,
  });
  useEffect(() => {
    if (!load) {
      setState({ data: null, error: null, loading: false });
      return;
    }
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let polling = false;
    let stalls = 0;
    const again = () => {
      timer = setTimeout(run, POLL_MS * (1 + stalls));
    };
    const run = async () => {
      try {
        const data = await load();
        if (!live) return;
        setState({ data, error: null, loading: false });
        const next = poll(data);
        polling = next != null;
        stalls = next === "stuck" ? stalls + 1 : 0;
        if (polling && stalls < TRIES) again();
      } catch (error) {
        if (!live) return;
        stalls += 1;
        if (polling && stalls < TRIES && transient(error)) again();
        else setState({ data: null, error: error instanceof Error ? error.message : String(error), loading: false });
      }
    };
    setState((current) => ({ data: current.data, error: null, loading: true }));
    run();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [key]);
  return state;
}
