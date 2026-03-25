.PHONY: build test clean

build:
	go build -o bin/trust-lens ./...

test:
	go test ./...

clean:
	rm -rf bin/
