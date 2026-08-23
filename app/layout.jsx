import "./globals.css";

export const metadata = {
  title: "Cadence | AI Hit Prediction & Commercial Risk Engine",
  description:
    "Predictive Commercial Risk Assessment for A&R Executive Committees — client-side audio scoring engine.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="bg-charcoal text-white antialiased">{children}</body>
    </html>
  );
}
