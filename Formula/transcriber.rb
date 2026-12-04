class Transcriber < Formula
  desc "Local transcription with speaker separation and speech measurements"
  homepage "https://github.com/annie-bennie/transcriber"
  url "https://github.com/annie-bennie/transcriber/archive/1cfc132d8a1a097d87d3384a7a3f75c6df90ae05.tar.gz"
  version "0.8.1"
  sha256 "551f6f3861d1f4d4b7797dcc465851d573f3dea8088ad6bb31edd3760c078927"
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
