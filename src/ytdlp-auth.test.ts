import { expect, test } from "bun:test";
import { getYtDlpAuthArgs, describeYtDlpFailure, isCaptionRateLimit } from "./ytdlp-auth.ts";

test("authentication is opt-in and preserves arguments with spaces", () => {
  expect(getYtDlpAuthArgs({})).toEqual([]);
  expect(getYtDlpAuthArgs({ YTDLP_COOKIES_FROM_BROWSER: "chrome:Profile 1" })).toEqual(["--cookies-from-browser", "chrome:Profile 1"]);
  expect(getYtDlpAuthArgs({ YTDLP_COOKIES_FILE: "/private/cookie file.txt" })).toEqual(["--cookies", "/private/cookie file.txt"]);
  expect(() => getYtDlpAuthArgs({ YTDLP_COOKIES_FROM_BROWSER: "chrome", YTDLP_COOKIES_FILE: "cookies.txt" })).toThrow("Set only one");
});

test("bot challenges have actionable guidance while unrelated errors survive", () => {
  for (const apostrophe of ["'", "’"]) {
    expect(describeYtDlpFailure(`Sign in to confirm you${apostrophe}re not a bot`)).toContain("YTDLP_COOKIES_FROM_BROWSER");
  }
  expect(describeYtDlpFailure("HTTP Error 503")).toBe("HTTP Error 503");
});

test("only subtitle-specific rate limits enable audio fallback", () => {
  expect(isCaptionRateLimit("ERROR: Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests")).toBe(true);
  expect(isCaptionRateLimit("ERROR: Unable to download webpage: HTTP Error 429: Too Many Requests")).toBe(false);
  expect(isCaptionRateLimit("ERROR: Sign in to confirm you're not a bot")).toBe(false);
  expect(isCaptionRateLimit("ERROR: Unable to download video subtitles: HTTP Error 403: Forbidden")).toBe(false);
});
