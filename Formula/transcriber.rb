class Transcriber < Formula
  desc "Local transcription with speaker separation and speech measurements"
  homepage "https://github.com/annie-bennie/transcriber"
  url "https://github.com/annie-bennie/transcriber/archive/ef77f0b71ad7a22eda8902ce8e3ed1dbee1dcca3.tar.gz"
  version "0.7.0"
  sha256 "1f1dc88a4651edc09e35f19a9c7ab5930d8df195ebab307d68ce809e5172d75c"
  license "MIT"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "python@3.11"
  allow_network_access! :build

  def install
    system Formula["python@3.11"].opt_bin/"python3.11", "-m", "venv", libexec
    system libexec/"bin/python", "-m", "pip", "install", "--no-cache-dir", buildpath
    system libexec/"bin/python", "-m", "pip", "check"
    bin.install_symlink libexec/"bin/transcribe"
  end

  test do
    assert_match "--format", shell_output("#{bin}/transcribe --help")
  end
end
