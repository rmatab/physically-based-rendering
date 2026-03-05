CXX      = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
LIBS     = -lglfw -lGLEW -lGL

pbr: main.cpp
	$(CXX) $(CXXFLAGS) -o pbr main.cpp $(LIBS)

clean:
	rm -f pbr

.PHONY: clean
