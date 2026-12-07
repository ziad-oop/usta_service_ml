import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

// mobile hosting
// const String apiUrl = 'http://10.0.2.2:5000';
const String apiUrl = 'http://127.0.0.1:5000';

// Shown when the server rejects the text (or sends no message)
const String nonsenseMessage = 'الكلام ده مش مفهوم، اكتب وصف واضح للمشكلة';

// ---------------------------------------------------------------------------
// Usta visual identity
// ---------------------------------------------------------------------------
class UstaColors {
  static const navy = Color(0xFF12235B);
  static const gold = Color(0xFFE0A52C);
  static const teal = Color(0xFF20B2A6);
  static const cream = Color(0xFFFAF6EE);
  static const sand = Color(0xFFF3EBDC);
  static const red = Color(0xFFC8442F);
  static const grey = Color(0xFF6B7280);
}

const List<String> _serif = ['Georgia', 'Cambria', 'Times New Roman', 'serif'];

void main() {
  runApp(const UstaApp());
}

class UstaApp extends StatelessWidget {
  const UstaApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'أسطى',
      builder: (context, child) =>
          Directionality(textDirection: TextDirection.rtl, child: child!),
      theme: ThemeData(
        useMaterial3: true,
        scaffoldBackgroundColor: UstaColors.cream,
        colorScheme: ColorScheme.fromSeed(
          seedColor: UstaColors.navy,
          primary: UstaColors.navy,
          secondary: UstaColors.gold,
          tertiary: UstaColors.teal,
          error: UstaColors.red,
          surface: UstaColors.cream,
        ),
        filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(
            backgroundColor: UstaColors.gold,
            foregroundColor: UstaColors.navy,
            disabledBackgroundColor: UstaColors.gold.withOpacity(0.5),
            minimumSize: const Size.fromHeight(52),
            shape: const StadiumBorder(),
            textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
          ),
        ),
        inputDecorationTheme: InputDecorationTheme(
          filled: true,
          fillColor: Colors.white,
          contentPadding: const EdgeInsets.all(16),
          hintStyle: const TextStyle(color: UstaColors.grey),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(14),
            borderSide: const BorderSide(color: Color(0xFFD9CDB5)),
          ),
          enabledBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(14),
            borderSide: const BorderSide(color: Color(0xFFD9CDB5)),
          ),
          focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(14),
            borderSide: const BorderSide(color: UstaColors.navy, width: 1.5),
          ),
        ),
        chipTheme: ChipThemeData(
          backgroundColor: UstaColors.sand,
          selectedColor: UstaColors.navy,
          showCheckmark: false,
          shape: const StadiumBorder(side: BorderSide.none),
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
        ),
      ),
      home: const RequestScreen(),
    );
  }
}

class RequestScreen extends StatefulWidget {
  const RequestScreen({super.key});

  @override
  State<RequestScreen> createState() => _RequestScreenState();
}

class _RequestScreenState extends State<RequestScreen> {
  final controller = TextEditingController();

  String? selectedService;
  bool loading = false;

  // Result state
  String? predictedService;
  double? confidence;
  String? errorMessage;

  // Talk to the Python API
  Future<void> predict() async {
    if (controller.text.trim().length < 5) {
      setState(() {
        predictedService = null;
        errorMessage = 'اكتب وصف المشكلة أولاً';
      });
      return;
    }

    // Clear the previous result and any previous automatic selection
    setState(() {
      loading = true;
      predictedService = null;
      errorMessage = null;
      selectedService = null;
    });

    try {
      final response = await http.post(
        Uri.parse('$apiUrl/predict'),
        headers: {'Content-Type': 'application/json; charset=UTF-8'},
        body: jsonEncode({'description': controller.text.trim()}),
      );

      final data = jsonDecode(utf8.decode(response.bodyBytes));

      if (response.statusCode == 200) {
        final service = data['service'];
        final accepted = service != null && data['is_confident'] != false;

        if (accepted) {
          setState(() {
            predictedService = service;
            confidence = (data['confidence'] as num?)?.toDouble();
            selectedService = service;
          });
        } else {
          // Nonsense or unclear text: show the message instead of a service
          setState(() {
            errorMessage = data['message'] ?? nonsenseMessage;
          });
        }
      } else {
        setState(() {
          errorMessage = data['error'] ?? 'حدث خطأ';
        });
      }
    } catch (e) {
      setState(() {
        errorMessage = 'تعذر الاتصال بالسيرفر';
      });
    }

    setState(() {
      loading = false;
    });
  }

  @override
  void dispose() {
    controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Column(
        children: [
          const _Header(),
          Expanded(
            child: ListView(
              padding: const EdgeInsets.all(20),
              children: [
                const Text(
                  'إيه المشكلة؟',
                  style: TextStyle(
                    fontFamilyFallback: _serif,
                    fontSize: 26,
                    fontWeight: FontWeight.bold,
                    color: UstaColors.navy,
                  ),
                ),
                const SizedBox(height: 6),
                const Text(
                  'وصّف المشكلة وهنوصلك بأقرب أسطى',
                  style: TextStyle(color: UstaColors.grey),
                ),
                const SizedBox(height: 16),

                TextField(
                  controller: controller,
                  textDirection: TextDirection.rtl,
                  textAlign: TextAlign.right,
                  keyboardType: TextInputType.multiline,
                  maxLines: 4,
                  decoration: const InputDecoration(
                    hintText: 'اكتب المشكلة هنا...',
                    hintTextDirection: TextDirection.rtl,
                  ),
                ),
                const SizedBox(height: 16),

                FilledButton(
                  onPressed: loading ? null : predict,
                  child: loading
                      ? const SizedBox(
                          height: 22,
                          width: 22,
                          child: CircularProgressIndicator(
                            strokeWidth: 2.5,
                            color: UstaColors.navy,
                          ),
                        )
                      : const Text('تحديد الخدمة'),
                ),
                const SizedBox(height: 20),

                if (errorMessage != null) _ErrorCard(message: errorMessage!),
                if (predictedService != null)
                  _ResultCard(
                    service: predictedService!,
                    confidence: confidence ?? 0,
                  ),

                const SizedBox(height: 24),

                const Text(
                  'أو اختار الخدمة بنفسك:',
                  style: TextStyle(
                    fontFamilyFallback: _serif,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    color: UstaColors.navy,
                  ),
                ),
                const SizedBox(height: 12),

                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    serviceButton('سباكة', Icons.water_drop_outlined),
                    serviceButton('كهرباء', Icons.bolt),
                    serviceButton('تكييف', Icons.ac_unit),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget serviceButton(String service, IconData icon) {
    final selected = selectedService == service;
    return ChoiceChip(
      avatar: Icon(
        icon,
        size: 18,
        color: selected ? UstaColors.gold : UstaColors.navy,
      ),
      label: Text(service),
      labelStyle: TextStyle(
        color: selected ? Colors.white : UstaColors.navy,
        fontWeight: FontWeight.w600,
      ),
      selected: selected,
      onSelected: (value) {
        setState(() {
          selectedService = value ? service : null;
        });
      },
    );
  }
}

// ---------------------------------------------------------------------------
// Brand header
// ---------------------------------------------------------------------------
class _Header extends StatelessWidget {
  const _Header();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: EdgeInsets.fromLTRB(
        20,
        MediaQuery.of(context).padding.top + 20,
        20,
        28,
      ),
      decoration: const BoxDecoration(
        color: UstaColors.navy,
        borderRadius: BorderRadius.vertical(bottom: Radius.circular(28)),
      ),
      child: Column(
        children: [
          Container(
            width: 60,
            height: 60,
            decoration: const BoxDecoration(
              color: UstaColors.gold,
              shape: BoxShape.circle,
            ),
            child: const Icon(Icons.build, color: UstaColors.navy, size: 30),
          ),
          const SizedBox(height: 12),
          const Text(
            'أسطى',
            style: TextStyle(
              fontFamilyFallback: _serif,
              fontSize: 30,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 2),
          const Text(
            'إيدين أمينة، قريبة منك',
            style: TextStyle(color: UstaColors.gold, fontSize: 13),
          ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Result card (only shown for accepted predictions)
// ---------------------------------------------------------------------------
class _ResultCard extends StatelessWidget {
  final String service;
  final double confidence;

  const _ResultCard({required this.service, required this.confidence});

  @override
  Widget build(BuildContext context) {
    final percent = (confidence * 100).round();

    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: UstaColors.sand,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'الخدمة المتوقعة',
                  style: TextStyle(color: UstaColors.grey, fontSize: 13),
                ),
                const SizedBox(height: 4),
                Text(
                  service,
                  style: const TextStyle(
                    fontFamilyFallback: _serif,
                    fontSize: 22,
                    fontWeight: FontWeight.bold,
                    color: UstaColors.navy,
                  ),
                ),
              ],
            ),
          ),
          Column(
            children: [
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
                decoration: BoxDecoration(
                  color: UstaColors.teal,
                  borderRadius: BorderRadius.circular(20),
                ),
                child: const Text(
                  '✓ واثق',
                  style: TextStyle(
                    color: Colors.white,
                    fontWeight: FontWeight.bold,
                    fontSize: 12,
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Text(
                '$percent%',
                style: const TextStyle(
                  fontFamilyFallback: _serif,
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: UstaColors.navy,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Error / nonsense card
// ---------------------------------------------------------------------------
class _ErrorCard extends StatelessWidget {
  final String message;
  const _ErrorCard({required this.message});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFFF9E1DC),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          const Icon(Icons.error_outline, color: UstaColors.red),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: const TextStyle(
                color: UstaColors.red,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ],
      ),
    );
  }
}