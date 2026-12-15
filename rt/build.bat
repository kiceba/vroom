@call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
@set CU=..\.cuda-venv\Lib\site-packages\nvidia\cu13
cl /nologo /O2 /EHsc /std:c++17 /DNOMINMAX bench.cpp /I%CU%\include /I..\references\optix-dev\include /Fe:bench.exe /link /LIBPATH:%CU%\lib\x64 cuda.lib advapi32.lib cfgmgr32.lib
