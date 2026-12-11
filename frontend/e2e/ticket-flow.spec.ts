import { expect, test } from "@playwright/test";

test("Order ticket end-to-end flow: arm -> confirm -> blocked by gate -> flatten", async ({ page, request }) => {
  await page.goto("/");
  // The app opens on the Today desk (day profit lock); the ticket lives on the Scalp & chart desk.
  await expect(page.getByTestId("today-desk").or(page.getByText("Waiting for today's figures"))).toBeVisible();
  await page.locator(".sb-item", { hasText: "Scalp & chart" }).click();

  // 0. Verify DecisionBar, execution-mode badge, and dual-theme switcher
  await expect(page.getByTestId("decision-bar")).toBeVisible();
  await expect(page.getByTestId("decision-bar")).toContainText("What changes it:");
  await expect(page.getByTestId("execution-mode-badge")).toContainText("Paper");
  // single sun/moon toggle in the header (10-Dec redesign): its label names the mode it switches to.
  // The start theme follows the browser's colour scheme (light in headless CI), so flip whichever way it is.
  const themeBtn = page.getByRole("button", { name: /^(Light|Dark) mode$/i });
  const startTheme = (await page.locator("html").getAttribute("data-theme")) ?? "dark";
  const otherTheme = startTheme === "dark" ? "light" : "dark";
  await themeBtn.click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", otherTheme);
  await themeBtn.click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", startTheme);

  // 1. Verify server-authoritative gates load in Trade workspace and ARM CALL is enabled
  const gatesGrid = page.locator("#ticketGates");
  await expect(gatesGrid).toContainText("Session 09:20–15:10");
  await expect(gatesGrid).toContainText("Shared Risk Budget");
  await expect(gatesGrid).toContainText("Kill Rules & Locks");

  const armCallBtn = page.locator("button.order-btn.call");
  const armPutBtn = page.locator("button.order-btn.put");
  const flattenBtn = page.getByRole("button", { name: /FLATTEN/i });

  await expect(armCallBtn).toBeEnabled();
  await expect(flattenBtn).toBeDisabled();

  // 2. ARM -> two-step confirmation card appears with live strike & stop risk
  await armCallBtn.click();
  const confirmBox = page.locator(".confirm-box");
  await expect(confirmBox).toBeVisible();
  await expect(confirmBox).toContainText("CONFIRM CALL");
  await expect(confirmBox).toContainText("Strike 25000 CE");

  // 3. CONFIRM -> LivePositionPanel + pos-box open, Reversal-Risk Meter renders, FLATTEN enables, and re-arming is gated
  await confirmBox.getByRole("button", { name: /CONFIRM/i }).click();
  await expect(confirmBox).toBeHidden();
  await expect(page.getByTestId("live-position-panel")).toBeVisible();
  await expect(page.getByTestId("reversal-risk-meter")).toContainText("of 3 flipped");
  await expect(page.locator(".pos-box")).toContainText("MANUAL CALL");
  await expect(flattenBtn).toBeEnabled();
  await expect(armCallBtn).toBeDisabled();
  await expect(page.getByTestId("ticket-block-reason")).toContainText("already open");

  // 4. FLATTEN -> closes open position into Confirmed Manual ledger and activates 180s manual cooldown gate
  await flattenBtn.click();
  await expect(page.locator(".pos-box")).toBeHidden();
  await expect(flattenBtn).toBeDisabled();
  await expect(page.locator("body")).toContainText("Confirmed Manual (Execution)");
  await expect(armCallBtn).toBeDisabled();
  await expect(gatesGrid).toContainText(/Cooldown \d+s/);

  // 5. BLOCKED BY GATE -> activate global KILL SWITCH (while clearing cooldown) and verify ticket locks fail-closed
  const scenRes = await request.post("/api/_e2e/scenario", {
    data: { scenario: "kill_switch" },
  });
  expect(scenRes.ok()).toBeTruthy();

  await expect(gatesGrid).toContainText("✗ Kill Rules & Locks");
  await expect(page.getByTestId("ticket-block-reason")).toContainText("KILL SWITCH");
  await expect(armCallBtn).toBeDisabled();
  await expect(armPutBtn).toBeDisabled();
});
