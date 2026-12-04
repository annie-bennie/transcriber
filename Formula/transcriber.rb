class Transcriber < Formula
  desc "Local transcription with speaker separation and speech measurements"
  homepage "https://github.com/annie-bennie/transcriber"
  url "https://github.com/annie-bennie/transcriber/archive/c15fb9570a1b9d4066293a30757295be226d1123.tar.gz"
  version "0.8.0"
  sha256 "1a1ee32743602762f317f8e9651f3d05820ac10f527bfd4ff0bc7147e054e052"
  license "MIT"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "python@3.11"
  allow_network_access! [:build, :postinstall]

  def install
    system Formula["python@3.11"].opt_bin/"python3.11", "-m", "venv", libexec
    system libexec/"bin/python", "-m", "pip", "wheel", "--no-deps", "-w", libexec, buildpath
    (bin/"transcribe").write <<~SH
      #!/bin/sh
      exec "#{libexec}/bin/transcribe" "$@"
    SH
  end

  # Install prebuilt extensions after Homebrew's dylib relocation pass.
  # Wheels such as tiktoken have no header space for a longer install name.
  def post_install
    system libexec/"bin/python", "-m", "pip", "install", "--no-cache-dir",
           libexec/"transcriber-#{version}-py3-none-any.whl"
    system libexec/"bin/python", "-m", "pip", "check"
  end

  test do
    assert_match "--format", shell_output("#{bin}/transcribe --help")
  end
end
